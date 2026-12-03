# M5.63: the crossing of two lines, planned again from a relaxed pair

> Opened 2026-11-30 from the author's answer on discussion #186 to the interim post of M5.62 ([discussioncomment-20036120](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20036120), 2026-11-30 20:17 UTC). Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md). The run it follows: part E of [M5.62](m5_62_task_details.md).

**Status: a plan in two stages, drafted on 2026-11-30 and audited four times that day.** Stage S (the static rows) was frozen on 2026-11-30, after the third audit of the plan and an audit of its own, and received the user's go that day. Stage X (the crossing) was not frozen on 2026-11-30; by the gating of § 1 it freezes when an audit of its own ends without a blocker, and runs after stage S has ended.

**Closed on 2026-12-01 at its static stage.** Stage S ran on 2026-11-30 and, at δ = 0.4, on 2026-12-01 (the findings and the review at the end of this document). Stage X never froze and never ran: the crossing continues as [M5.65](m5_65_task_details.md), which takes the author's answers of 2026-12-01 and writes its own plan.

## The ask (2026-11-30)

Part E of M5.62 did not run its crossing: two controls of the stepper were not met on the analytic seed, and the relaxed J line was found to be a structure of its own (a core with the eigenvalues of the K line's inside a ring where two eigenvalue branches exchange rank). The interim post asked the author three choices for a new plan, with a default for each; the author took the three defaults and added two things.

| Choice | The Author's Answer |
| --- | --- |
| The seed | "**Yes,** a pair relaxed at rest, with the stepper's controls repeated on that seed." |
| What a J line is | "**Yes,** cross the relaxed J structure with a K line and report it as such. Please also add one cheap static row first: break the axial symmetry with a small seeded tilt and see whether a piece leaves the axis." |
| The action | "**Yes,** M5.42 with L₁ = 0.03 and M5.47's time part." |
| Added: the resolution | "**Run at δ = 0.5,** or with a finer spacing at δ = 0.32, so that every core spans at least about two spacings" |

The author's reasons, in their words (evidence, not resolution). On the relaxed J line: "In Q₈, J = I·K, and a rank exchange is exactly where a class label changes meaning. Your reader's NOT RESOLVED is the honest word." On the action: the "no frame kinetic term" of capstone 5.0 "concerns isolated *charged* textures, whose energy grows with the box when the gaps are open. It does not forbid a small L₁ for neutral line crossings." On the resolution: on their lattice "a line's core costs nothing unless the lattice resolves it", and the core radii of part E at δ = 0.32 (0.34 for the K and J lines) "are below your spacing of 0.375", while the lines at δ = 0.5 "are resolved". On why the run matters: the complex four-line flag of capstone 5.0 "has no line defects", so "Your part E, on the real frame, is therefore the 2108-relevant line work."

## TASK PLANNING (2026-11-30; two stages: S frozen, X not frozen)

This plan succeeds the plan of part E of [M5.62](m5_62_task_details.md) (§ PART E, E.1 to E.16; its findings E.17 to E.24 and the interim record at the end of that document). Every rule a reader needs is restated here; where a rule of part E is reused unchanged, the plan says so and states it again.

### 1. The two stages, the sentences they answer, and the gating

**Why two stages.** The author asked for the static row "first". Its rows, readers and words depend on nothing the crossing decides (no box of the pairs, no start height, no read window, no ball), so stage S was frozen on 2026-11-30, before the reader of the crossing was settled, to run first. Stage S is self-contained: a builder given only the header, the ask and the sections S.1 to S.9 can build and run it. Stage X reads the word of stage S (X.5) and so starts only after stage S has ended.

| Stage | Sections | Rows | State |
| --- | --- | --- | --- |
| S, the static rows | S.1 to S.9 | rows T (the tilted J lines) and rows R (their symmetric twins and the K lines), half-width 12 | frozen on 2026-11-30 |
| X, the crossing | X.1 to X.15 | rows L, the relaxed pairs, P, P0, M, the crossing rows, their controls | not frozen on 2026-11-30; freezes when its own audit ends without a blocker |

**The sentences this run answers (evidence, not resolution).**

| Sentence | Where | Stage And Rows | What The Run Cannot Say |
| --- | --- | --- | --- |
| "one cheap static row first: break the axial symmetry with a small seeded tilt and see whether a piece leaves the axis" | the answer of 2026-11-30 | S: rows T | a piece that leaves only under a larger or another tilt |
| "Run at δ = 0.5, or with a finer spacing at δ = 0.32, so that every core spans at least about two spacings" | the same answer | S and X: the rule RES (S.3, X.3) | |
| "cross the relaxed J structure with a K line and report it as such" | the same answer | X: every J/K row, from a relaxed pair (X.6) | what an unrelaxed J line does |
| "Two classes whose third class (the bridge) is the cheapest, so that a bridge has its best chance. Use unequal gaps with δ = 0.32, plus an equal-gap control. Use two approach speeds, about 0.3 and 0.6 of the line's transverse wave speed." | the answer of 2026-11-29 05:40 UTC ([discussioncomment-19992806](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-19992806)), label E1 | X: J/K at δ = 0.5 (equal gaps), Q1, Q2; at δ = 0.32 (unequal gaps), X1 | unequal gaps at the faster speed, by default (X.3, EQ1); the words X.9 lists as not reachable on a row |
| "Include a same-class pair as a control: it should reconnect." (OW62-E1, kept "as stated" on 2026-11-29 18:34 UTC, [discussioncomment-20006631](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20006631)) | label E1 | X: S1, S2 at δ = 0.5, scored; S1u at δ = 0.32, printed (X.10, EQ3, EQ4) | |
| "A dynamic crossing run (finite approach speed, unequal gaps) decides between them." | capstone 5.0, Part I, the passage on reconnection (a bridge with two junctions; lines that hang "and no bridge forms") | X: Q1, Q2 and X1, reported beside the two cases, not scored (X.10) | |

Capstone 5.0 lists "the dynamic crossing of two line classes (OpenWave M5.62, part E) for the real-frame case" among its next gates. The passages read register no prediction with a number or a probability for this run, and name no functional, box or core radius for the native test of the second case (lines that hang 5 to 6 core radii apart, "gradient flow, equal gaps").

**Gating.** Stage S: (1) the three audits of this plan, folded (§ The plan audits); (2) the user's go for stage S. Stage X: (1) an audit of stage X that ends without a blocker, folded; (2) the plan posted to the author on discussion #186 with the questions of X.12 and the word of stage S; the author's answer, or the user's ruling to run on the defaults; an answer that changes a rule is folded in a dated amendment before the go, and an answer that adds rows is folded with the proof of X.9 run on their geometry; (3) stage S ended; (4) the user's go for stage X. The long jobs of both stages share the ceiling of twelve with any other run of the machine.

## STAGE S: THE STATIC ROWS (frozen 2026-11-30)

### S.1 Scope, limits, done

**Scope.** Relax the J line of part E with a small seeded frame tilt that breaks its axial symmetry, beside its untilted twin, at δ = 0.32 and 0.5 and two spacings each, and read whether a piece leaves the core; relax the K lines at δ = 0.32 on the same spacings. The untilted twins and the K lines decide whether a spacing resolves the cores (RES, S.3).

**Limits.** (1) The action of S.2 with toy parameters, half-width 12, faces held: a word holds on this lattice action, not in a continuum limit. (2) The faces are held at the untilted analytic line, so a piece can leave the core only between held ends: a piece that leaves is a bowed piece. (3) One tilt form at two sizes. (4) A relaxation by L-BFGS-B ends at a gradient gate; a stop near a symmetric saddle is guarded by the two sizes, the tight gate and the rule on the symmetry defect, not excluded. (5) A piece is read only inside the window of S.3 (k).

**Definition of done.** Every control of S.5 met or recorded as not met with its cost applied; every row of S.6 with its end word; RES at every δ and spacing; every row T with one word of S.7 or "no label" with its reason; the word at each δ; the prints of S.7; the findings embed the cross-sections of every row in the planes of (k); a numbers check on a different model and an adversarial audit in a fresh context with a neutral brief; `check-docs --changed` clean.

### S.2 The action and the threshold

The static action of [M5.42](m5_42_task_details.md) at $J = 0$ on the mirror-averaged stencil, coded in [`m5_42_eq42.py`](../scripts/m5_42_eq42.py), unchanged:

```math
U = h^3 \sum_n \Big[ L_1 \sum_i \lVert \partial_i M \rVert^2 + \kappa \sum_{i \lt j} \lVert [\partial_i M, \partial_j M] \rVert^2 + v \sum_{k=1}^{3} \big( \mathrm{tr} \ M^k - c_k \big)^2 \Big]
```

with $c_k = 1 + \delta^k$, $L_1 = 0.03$, $\kappa = v = 1$, the outer shell of nodes held. The vacuum is $D = \mathrm{diag}(1, \delta, 0)$ with eigenvectors $e_1, e_2, e_3$. A half-turn line about $e_a$ is named I, J or K for $a$ = 1, 2, 3. The core threshold is $g_{\ast} = \tfrac{1}{2} \min(\delta, 1 - \delta)$ (0.16 at δ = 0.32, 0.25 at δ = 0.5). With the eigenvalues $\lambda_1 \le \lambda_2 \le \lambda_3$ of a node, its lower gap is $\lambda_2 - \lambda_1$, its upper gap $\lambda_3 - \lambda_2$, its least gap the smaller of the two; a node is a core node if its least gap is below $g_{\ast}$, and a core node is of K kind if its upper gap is below $g_{\ast}$ (on the stored ends of part E: the K lines and the core of each relaxed J line), of I kind otherwise (the I lines and the ring of each relaxed J line).

**Analytic lines** (used by the seeds and the controls). A straight line of class $a$ along $x$ at $(y_0, z_0)$ with core blend $r_s$: $M = R_a(\theta) D' R_a(\theta)^{\mathsf T}$ with $\theta = \tfrac12 \mathrm{atan2}(z - z_0, y - y_0)$, $R_a$ the rotation about $e_a$, and $D'$ the vacuum with the two eigenvalues turned by the line replaced by $m \pm \tfrac12 w \Delta$ ($m$ their mean, Δ their difference, $w = 1 - e^{-(r / r_s)^2}$, $r$ the distance to the line); part E's `calib_line_M`. Two parallel lines with disjoint supports: part E's construction of `strands_M` (the plane bisecting the two lines splits the space; each line's angle lives in its own half with an image across the bisector, and $D'$ there is blended by that half's line), each line with its own core blend.

### S.3 The readers of stage S

**(a) The class reader (part E, E.4 (a), unchanged).** On a closed circle of 720 points, $M$ by trilinear interpolation; at each point the eigenframe $F$ (columns in ascending eigenvalue, the first flipped if $\det F \lt 0$) gives a unit quaternion $q(F)$, defined up to right multiplication by $Q_8$; the lift is carried along the circle,

```math
q_{n+1} = \underset{g \in Q_8}{\arg\max} \ \langle q_n , q(F_{n+1}) \, g \rangle , \qquad h = q_0^{-1} q_N \in Q_8
```

and the conjugacy class of $h$ is returned: 1, $-1$, I, J or K. A read is valid only if the least gap on the circle is at least $g_{\ast}$ and the largest rotation between neighboring points is at most 30 degrees; otherwise INVALID. The class is named by the rank of the eigenvalue of the turn's axis (largest I, middle J, smallest K); where two eigenvalue branches exchange rank the same rotation is named differently on the two sides (H9). **Rule:** a class that enters a word is read on a circle that crosses no band and lies inside none.

**The planes.** Every read of this stage in a plane across the line uses grid planes only: the five planes of nodes nearest to $x = 0, \pm 1, \pm 2$ (at $h$ = 0.5 and 0.25: $0, \pm 1, \pm 2$; at 0.375: $0, \pm 1.125, \pm 1.875$; at 0.3: $0, \pm 0.9, \pm 2.1$). No value is interpolated between planes.

**Clusters.** In a plane, the clusters are the 8-connected sets of core nodes; the centroid of a cluster is weighted by $g_{\ast}$ minus the node's least gap.

**(j) The pieces of a line (part E, E.16, with one change; a print).** In each plane: the clusters, their centroids and their holonomies on circles of radius 0.75, 1.0 and 1.5 about the centroid, a circle being drawn only if its radius is below the least distance from the centroid to a core node of another cluster.

**(k) The reader of the static row.** In each of the five planes, the clusters whose centroid lies within 10 of the box axis. **The core cluster** is the cluster that holds the most K-kind nodes (the K-like core of the J line, wherever it moved); if no cluster holds one, the cluster whose centroid is nearest the box axis. Every other cluster is a *candidate*. A candidate is a **piece** if (1) it lies outside every other cluster (the node nearest its centroid is not in a hole of another cluster, holes filled with the background 4-connected, the default of `scipy.ndimage.binary_fill_holes`), (2) its centroid lies at least 1.0 from the core cluster's centroid, and (3) its class by (a), on the smallest valid circle among the radii 0.75, 1.0 and 1.5 that is below the least distance from its centroid to a core node of another cluster, is I, J or K. **The whole** is the class on the circle about the common centroid (the plain mean of the clusters' centroids) whose radius is the largest distance of their core nodes from it plus 1.0; if that circle comes within 0.5 of the box's faces, the whole is NOT READ. **The window of a readable piece** (H10 (7), synthetic K and I lines with the record's core radii and no ring): a piece is read at a distance from the core of 2.0 to 9.0 at δ = 0.32 and 2.5 to 9.0 at δ = 0.5; nearer, its class circles cross its own core or the core cluster; farther, the whole is not read. With a ring still present, a piece must also lie 1.5 clear of the ring's nodes. The symmetry defect is

```math
e_{\mathrm{sym}} = \max_{n} \big\lVert F \, M(R x_n) \, F^{\mathsf T} - M(x_n) \big\rVert_F
```

over every node, with $R$ the quarter turn of the cross-section about the box axis and $F$ the eighth turn of the frame about $e_2$ that the analytic J line carries (the sign fixed by that line, on which $e_{\mathrm{sym}} = 5 \times 10^{-16}$ at plan time); on the seed of S.4, $e_{\mathrm{sym}} = 0.68 \ \varepsilon$ at δ = 0.32 and $0.50 \ \varepsilon$ at δ = 0.5.

**(l) The core radius, the band and its edges.** In the plane $x = 0$, about the box axis: the azimuthal mean of the least gap on circles of radius 0 to 6 in steps of 0.02, 72 azimuths each, values by trilinear interpolation (part E, `core_radius`); $r_c$ is the radius at which the mean first reaches $g_{\ast}$, interpolated linearly between the two radii that bracket it; the band is any further radial interval on which the mean stays below $g_{\ast}$, with its inner and outer edges $R_{\mathrm{in}}$, $R_{\mathrm{out}}$ ($R_{\mathrm{out}} = r_c$ without a band).

**RES (the resolution rule of stage S).** At each δ and spacing, RES is read by (l) on the untilted twin and on the K line of that δ and spacing (S.6), whose cores stay on the box axis by the symmetry of the seed and the lattice; it is met if $r_c \ge h$ on both. The rows T of that δ and spacing take that result: if RES is not met, each reads no label (UNRESOLVED). RES is not read on the rows T themselves, where a core that moved off the axis would read $r_c$ near 0 about the axis (H10 (6)); the $r_c$ of a row T about its core cluster's centroid is printed. The band is printed with its width over $2h$ and decides nothing. **Basis.** The author's sentence and their reading of the record: the post's table gave $r_c$ at spacing 0.375, where 0.34 is "below your spacing" (ratio 0.91) and the lines at δ = 0.5, with $r_c$ from 0.72, "are resolved" (ratio 1.92 and above); any threshold above 0.91 and up to 1.92 reproduces that reading, and the plan takes 1. **The reader's bias** (control RC, analytic K at δ = 0.32, core blend 0.6): 25.3, 16.7, 7.1 and 3.7 percent low at spacings 0.5, 0.375, 0.3 and 0.25 (ratios 0.62, 0.83, 1.04, 1.24); I cores read up to 1.3 percent high, but RES reads only K-like cores, on which the bias is downward, so it withholds rather than passes. The ratios of the record: 1.44 and 1.92 at δ = 0.5 ($h$ = 0.5, 0.375), 1.12 and 1.35 at δ = 0.32 ($h$ = 0.3, 0.25).

### S.4 The seeds and the relaxation

**The seed.** The analytic J line of S.2 along the box axis with core blend 0.6 (part E's rows R), turned by a frame tilt that is largest on the axis at the center of the box and vanishes on its faces:

```math
M_T(x) = R_t(x) \, M_R(x) \, R_t(x)^{\mathsf T} , \qquad R_t = e^{\varepsilon \, b \, G_1} , \qquad b = e^{-(r / 5)^2} \cos^2 \frac{\pi x}{2 H}
```

$r$ the distance to the axis, $H = 12$ the half-width, $G_1$ the generator of rotations about $e_1$, at two sizes, $\varepsilon = 0.1$ and 0.3 (rad). The tilt is zero on the faces $x = \pm H$ and at most $0.0032 \ \varepsilon$ (below 0.001 rad at both sizes) on the four others, which are held at the untilted analytic line, so the faces carry no asymmetry; the factor along $x$ makes the tilt vary along the line. **What the tilt does, and the basis of its choice.** The tilt is a conjugation by a rotation that varies in space: it leaves every eigenvalue of every node unchanged and lifts nothing by itself. It breaks the equivariance of the J line (the symmetry defect of (k) is $0.68 \ \varepsilon$ and $0.50 \ \varepsilon$) and is not a pure gauge: it raises the seed's energy by 0.0116 and 0.0102 at ε = 0.1 and by 0.104 and 0.092 at 0.3 (δ = 0.32 and 0.5, $U$ 56.4). Its axis $e_1$ is not the line's own axis $e_2$, so it is not a symmetry of the line; the relaxation then decides whether the broken symmetry grows into a piece or relaxes away. The form, the width 5 (reaching the ring of the record, radius 2.6 to 5.3) and the two sizes (so that a word does not hang on one amplitude, and a stop near a symmetric saddle at the smaller size is told by the larger) are the plan's choice.

**The relaxation and the gate.** L-BFGS-B over the free nodes on `m5_42_eq42.Model` at $J = 0$ (memory 20, no restart), as rows R of part E, with the gate $\max \lvert \partial U / \partial m \rvert / h^3$ read at the optimizer's stop. End words: CONVERGED if the gate is at most $10^{-5}$, whatever the optimizer's message (printed); LOOSE if it lies above $10^{-5}$ and at most $10^{-3}$; CAPPED at 10000 iterations; ABNORMAL at any other stop with the gate above $10^{-3}$. Only a CONVERGED row gives a word or enters the energy comparison; a LOOSE, CAPPED or ABNORMAL row reads no label with its end word. **Basis of the gate.** On the stored relaxed J ends of part E a leftover tilt of the seed's form raises the gate by 0.057 (δ = 0.5) and 0.070 (δ = 0.32) per radian. A gate of $10^{-3}$ would allow a leftover tilt of about 0.018 rad, a symmetry defect of 0.019 to 0.020 (above the threshold of SYMMETRIC HELD, 0.0050 and 0.0068) and an energy $2.8 \times 10^{-5}$ to $3.6 \times 10^{-5}$ of $U$ (above the energy read at $10^{-6}$). A gate of $10^{-5}$ bounds the leftover tilt by $1.8 \times 10^{-4}$ and $1.4 \times 10^{-4}$ rad, the defect by $2 \times 10^{-4}$ and the energy by $4 \times 10^{-9}$ of $U$. The rows R of part E reached gates of $6.4 \times 10^{-8}$ to $9.5 \times 10^{-6}$ in 286 to 790 iterations, inside the cap of 10000; the stored twins and K lines at δ = 0.5 meet the gate of $10^{-5}$ (part E: $4.8 \times 10^{-6}$ and $9.5 \times 10^{-6}$ for R-J50-050 and R-J50-0375; $6.4 \times 10^{-8}$ and $4.7 \times 10^{-7}$ for R-K50-050 and R-K50-0375).

### S.5 The controls of stage S

One rule: a control not met after its try cap (three) means no read from the instrument it guards; between tries only a defect of the script may change, never a threshold or an input, each change logged. The builder develops the readers on the constructions below at δ = 0.4 and with every position shifted by 0.13; the first run on the inputs below is try 1. A failing input must make its control fail; the expected way is printed, and a failure in another way is a deviation, not a defect. Every control runs at the spacings of the rows (δ = 0.32: 0.3 and 0.25; δ = 0.5: 0.5 and 0.375), on grids of half-width 12 with a node on the axis, before any row.

| Control | Input | The Answer It Must Return | An Input That Fails It | It Guards |
| --- | --- | --- | --- | --- |
| H1, one line | analytic lines of classes I, J, K (core blend 0.8) along the axis; circles of radius 3 about the axis and 1.5 beside it at a distance of 3 | I, J, K around; 1 beside; valid (part E, E.17: met) | a frame without the sign choice of (a): INVALID | every class read |
| H5, a melted core | the analytic J line (blend 0.6), a circle of radius 0.3 about the axis | INVALID (part E: least gap 0.075 and 0.089 against 0.16) | the gap bound removed: a class is returned | every class read |
| H8, the pieces | two parallel analytic lines I and K with disjoint supports (product J), core blend 0.6, 1.0 to 4.0 apart; one analytic J line | from 1.5 apart: I and K on circles of radius 0.75, J around both; the single line: one cluster, J (part E, E.17: met) | at δ = 0.32, a pair 1.0 apart: a circle of radius 1.5 about one piece reads J, valid | print (j); reader (k) |
| H9, a rank exchange | $M = R_{e_2}(\varphi / 2) \ \mathrm{diag}(m + \tfrac12 w, \ b, \ m - \tfrac12 w) \ R_{e_2}(\varphi / 2)^{\mathsf T}$, φ the angle about the axis, $b = \delta + (-0.165 - \delta) s$, $m = 0.5 + 0.269 \ s$, $s = e^{-(r / 3)^2}$, $w = 1 - e^{-(r / 0.6)^2}$: the two lowest branches cross exactly on a circle | K on circles inside the band, INVALID on it, J outside (plan time: K at radius 0.5 to 2.0, INVALID 2.5 to 3.5, J from 4.0, at δ = 0.32; K to 1.0, INVALID 1.5 to 3.0, J from 3.5, at 0.5) | the plain analytic J line: J inside | the rule of (a); reader (k) |
| H10, the static row | each input read as the end of a row whose seed is the tilted line of S.4 at ε = 0.1 (plan time: $e_{\mathrm{sym}}$ of that seed 0.068 at δ = 0.32, 0.050 at 0.5); K lines with core blend 0.66 (δ = 0.32) and 0.95 (δ = 0.5), I lines with 1.26 and 1.23 (the record's core radii 0.34, 0.79 and 1.05, 1.02); positions $(y, z)$: (1) the field of H9; (2) K at (0, 0) and I at (0, 3), disjoint supports; (3) the analytic J line (blend 0.6) with a tube along $x$ at (0, 3) where the two lowest eigenvalues are set to $\lambda_1$ and $\lambda_1 + (\lambda_2 - \lambda_1)(1 - e^{-(\rho / 0.6)^2})$, ρ the distance to the tube's axis, the eigenvectors kept; (4) the field of H9 turned by $e^{\varepsilon e^{-(r/3)^2} G_1}$, ε = 0.1 and 0.3, not relaxed; (5) the field of H9 with its core blend and turning angle centered at (0, s), s = 1.5 at δ = 0.32 and 1.0 at δ = 0.5, its profiles $b$ and $m$ about the axis; (6) a moved core: K at (0, −0.6) with I at (0, 2.4), and K at (0, −1.2) with I at (0, 1.0), at δ = 0.32; K at (0, −1.6) with I at (0, 1.0) at δ = 0.5; read with RES applied, its twin the K line of (2) on the axis | (1) SYMMETRIC HELD; (2) PIECE LEFT, I; (3), (4), (5) no label; (6) PIECE LEFT, I, with RES met on the twin ($r_c$ 0.327 and 0.330 at δ = 0.32, 0.797 and 0.791 at 0.5); plan time: all as stated | (3) read with a piece counted on its offset alone, its class unread: PIECE LEFT; (5) read with the core cluster taken as the nearest to the axis and no enclosure test: PIECE LEFT, K; (6) read with the core cluster taken as the nearest to the axis (the second input at δ = 0.32, the input at 0.5): PIECE LEFT, K; and RES read on the row about the box axis at δ = 0.32: $r_c$ 0.0 to 0.06, UNRESOLVED | the words of S.7, RES |
| H10 (7), the window | K at (0, 0) and I at (0, s), s = 1.0 to 10.5, the blends of H10 | PIECE LEFT, I, for s from 2.0 to 9.0 at δ = 0.32 and from 2.5 to 9.0 at δ = 0.5; no label outside (plan time: as stated at all four spacings) | | the window of (k) |
| RC, the core radius | the analytic I and K lines with core blend 0.6, on the axis | within 8 percent of the closed form where the closed form is at least $h$ (plan time: at most 7.1 percent) | the radius of the first node whose gap reaches $g_{\ast}$: off by up to 60 percent | RES |

All run on the stage's own script under `--selftest` before any row.

### S.6 The rows of stage S

| Row | δ | Line | Spacing ($N$) | Seed |
| --- | --- | --- | --- | --- |
| T-J50-050-a, -b | 0.5 | J | 0.5 (49) | tilt 0.1, 0.3 |
| T-J50-0375-a, -b | 0.5 | J | 0.375 (65) | tilt 0.1, 0.3 |
| T-J32-030-a, -b | 0.32 | J | 0.3 (81) | tilt 0.1, 0.3 |
| T-J32-025-a, -b | 0.32 | J | 0.25 (97) | tilt 0.1, 0.3 |
| R-J32-030, R-J32-025 | 0.32 | J | 0.3, 0.25 | untilted: the twins at δ = 0.32 |
| R-K32-030, R-K32-025 | 0.32 | K | 0.3, 0.25 | untilted: the K lines at δ = 0.32 |
| R-J50-050, R-J50-0375, R-K50-050, R-K50-0375 | 0.5 | J, K | 0.5, 0.375 | the stored end fields of part E (published inputs, not rerun): the twins and the K lines at δ = 0.5 |

Half-width 12 for every row; $N = 2H / h + 1$; the axis through a node. Twelve relaxations.

### S.7 The words, the prints, the expectations

**The words of one row T** (read by (k) at the end of a CONVERGED row, at a δ and spacing where RES is met; otherwise no label with the reason):

| Word | Rule | Basis |
| --- | --- | --- |
| PIECE LEFT | in every one of the five planes exactly one piece; the same piece class in all; the whole reads J, valid, in all | the plan's choice; H10 shows each part can fail |
| SYMMETRIC HELD | no plane holds a piece, and $e_{\mathrm{sym}}$ at the end is at most 0.1 of its value on the row's own seed | the plan's choice: the tilt relaxed away by at least ten times |
| no label | anything else, with the reason: SEVERAL PIECES (a plane with two or more); ASYMMETRIC, NO PIECE; PIECE IN SOME PLANES; WHOLE NOT J; WHOLE NOT READ; UNRESOLVED (RES); the end word | |

**The word at a δ and spacing:** PIECE LEFT if both sizes read PIECE LEFT with the same class; SYMMETRIC HELD if both read SYMMETRIC HELD; otherwise no label (TILT-DEPENDENT). **The word at a δ** stands if the two spacings agree. **Beside it, for stage X:** at each δ and spacing, whether both tilted ends lie below the twin by more than $10^{-6}$ of the twin's $U$.

**Printed.** $U$ of each row against its twin, $(U_T - U_R) / U_R$ and per unit length (the trapezoid over the planes of the slab $\lvert x \rvert \le 6$, end planes at half weight); per plane, the core cluster's distance from the box axis (CORE MOVED when above 0.5), each candidate's distance from the core, its class and whether it is enclosed; $r_c$, $R_{\mathrm{in}}$, $R_{\mathrm{out}}$ and the band's width over $2h$ of the twins and K lines, and $r_c$ of every row T about its core cluster's centroid; print (j) on the planes nearest $\pm 2$; the end word, the gate and the optimizer's message; $e_{\mathrm{sym}}$ every 100 iterations. "A split of J is expected" (the author, 2026-11-29) is quoted beside the word of each δ, unscored, as part E's amendment ruled (E.16): it names no row, time or separation.

**Registered expectations of the drafter** (no script uses them; scored by the letter of each row).

| # | Expectation | Confidence | Contradicted By |
| --- | --- | --- | --- |
| EX1 | the word at δ = 0.32 is PIECE LEFT | 40 percent | any other word at δ = 0.32 |
| EX2 | the word at δ = 0.5 is SYMMETRIC HELD | 45 percent | any other word at δ = 0.5 |
| EX11 | RES is met at spacing 0.3 at δ = 0.32 (on R-J32-030 and R-K32-030) | 55 percent | RES not met there |

### S.8 The machine, the cap, the cut rule

Each row and each control set is one single-threaded process (thread variables set to 1 before NumPy loads), under the shared ceiling of twelve; the stage uses at most four slots. Twelve L-BFGS-B chains on half-width 12 ($N$ 49 to 97), the class of rows R of part E; no dynamics. Queue: the controls of S.5; then δ = 0.5 (rows T), then δ = 0.32 (rows R, then rows T). Cap: 12 hours of wall time from the go of stage S (the plan's choice); at the cap the rows not finished are cut from the end of the queue and read CUT, and a word that needed a cut row reads no label (cap). Sub-agents: one builder, one numbers check on a different model, one adversarial audit in a fresh context with a neutral brief.

### S.9 Research body, faults, deviations, not computed

**Research body.** Scripts `m5_63_s_seeds.py` (the tilt seed, the analytic lines and the control fields of S.5), `m5_63_s_reads.py` (readers (j), (k), (l), RES and the words; imports `m5_62_e_reads.py` unchanged; the controls of S.5 under `--selftest`), `m5_63_s_run.py` (the rows; imports `m5_62_e_run.py` and `m5_42_eq42.py` unchanged), `m5_63_s_report.py`, in [`../scripts/`](../scripts/); summary `m5_63_s_summary.json` in [`../data/`](../data/) (tracked, under 1 MB); end fields local, indexed by the manifest, with their regeneration commands in the findings; plots `m5_63_s_*.png` in [`../plots/`](../plots/).

**Faults, each as a rule of this stage.** The centroid distance in part E's SPLIT rule: distances that decide a word or a print are measured to the nearest core node of another cluster, and SPLIT is replaced by the words of S.7. A class reader with no control on a rank exchange: H9 and H10 (5). Cores below the spacing: RES and RC. The readers debugged on the control inputs: development inputs differ from control inputs. An abnormal end of the optimizer read after the run: the gate decides, written before the run. Tensions that counted both end planes whole: energies per length by the trapezoid. A resolution rule read about a center the core can leave, a gate looser than the reads it serves, a core chosen by its distance to the axis, and controls built on inputs left undefined (the audit of stage S): RES on the twins and K lines, the gate of $10^{-5}$, the core cluster by kind, every construction written in S.2 and S.5.

**Deviations.** None at the plan; anything forced off it takes the conservative option and is logged here.

**Not computed.** Tilts of other forms or sizes; faces other than held; δ other than 0.32 and 0.5; a piece outside the window of (k); any dynamics.

## STAGE X: THE CROSSING (not frozen: freezes when its own audit ends without a blocker)

> Note of 2026-12-01: this draft was never frozen and never ran. It is superseded by the plan of [M5.65](m5_65_task_details.md) and is kept as written, with the findings of its fourth audit recorded in the section on the author's answer on the gaps.

### X.1 Scope, what the plan-time reads changed, limits, done

**Scope.** Cross the relaxed J structure with a K line, and a K line with a K line, at δ = 0.5 and 0.32, from pairs relaxed at rest and boosted to the approach speeds; read the word of the two cores from the history of the snapshots, with the ring of the J structure read as an object beside it; score OW62-E1. The step, the action's time part, and the readers that stage S does not use are defined here; the class reader (a), print (j) and readers (k), (l) are those of S.3.

**Unequal gaps against the resolution condition.** Every row family runs at δ = 0.5, and the slow speed at δ = 0.32 on spacings 0.3 and 0.25, with a registered fallback to 0.25 and 0.2 (X.3). Whether the two-spacing rule reads a moving core at rest or contracted by $\gamma = (1 - u^2)^{-1/2}$ is put to the author (EQ1); by default it reads the contracted core, and rows at δ = 0.32 and u = 0.6 are then not in the default list.

**What the plan-time reads changed** (probes on analytic and synthetic fields, on fields built from the stored end fields of part E, and on synthetic histories; no relaxation of a line or a pair at the grids of the plan, no time stepping of any seed).

| Read | What It Showed | What It Changed |
| --- | --- | --- |
| The step at finer spacings | $\omega_{\max}^2 = 12 / h^2 + m_{\mathrm{heavy}}^2$ with $m_{\mathrm{heavy}}^2$ = 495.92 (δ = 0.32) and 538.51 (δ = 0.5): the heavy branch dominates; at $\Delta t = 0.02$, $\omega_{\max} \Delta t$ = 0.48 to 0.53 from $h = 0.5$ to 0.25 | $\Delta t = 0.02$ on every row (X.2) |
| The typing of core nodes on the stored end fields of part E | K lines K-kind only, I lines I-kind only, each relaxed J line one K-kind core and one I-kind ring (node radii 3.69 to 5.26 and 2.55 to 3.77); no node with both gaps below the threshold | the crossing is read on the K-kind cores; the ring is an object of its own (X.4 (b), (r)) |
| The ring in the graph of the ports (the first fold), and ports on the lateral shell only | fused ports once the ring overflows the ball; then lost ports for a line that keeps its speed (S2's free pass and elastic rebound, Q2's elastic rebound at u = 0.6: no label at both spacings) | part E's ports on the graph without the ring; the end of the read (X.9) |
| Typing a node by the smaller of its gaps | a K line crossing the band is cut in two (an X1 hang reads no label from $t = 7.25$) | K kind whenever the upper gap is small (X.4 (b)) |
| The tracker of part E near the ring | off by 1.82 to 1.83 for a K line stopped 0.3 short of the ring; on K-kind nodes, 0.03 to 0.04 | reader (e) on K-kind nodes; W5 |
| The class circle of the K line in the planes $y = \pm 4$ (the second fold's reader (f)), on the stored J ends with a K line's circle composed in | at δ = 0.32 the circle lies in A's band (least gap 0.000) for every height of B within 4.75 of A, 5.5 and 6.25 with the ring 10 and 20 percent larger; at δ = 0.5 valid on the record, invalid within 2.75 and 3.75 of A for the larger rings; in the planes $\lvert y \rvert = R_{\mathrm{out}}(A) + R_{\mathrm{out}}(B) + 2$ (7.62 and 6.57 on the record, up to 8.67 and 7.33 for the larger rings) valid at every height read (0.5 to 8 from A), at both spacings and all three sizes | B's class planes moved out of A's band (X.4 (f)) |
| The branches inside the ring of the stored J ends | at radius 1 the eigenvector along $e_2$ (A's axis) carries the lowest eigenvalue ($-0.118$ at δ = 0.32, $-0.059$ at 0.5), and the branch that falls to 0 far out (the axis of a K line) carries the middle one (0.518, 0.616 to 0.619) | inside the ring A's core is named K and a K line J: their axes are orthogonal, so they do not commute, there as outside; RECONNECT on a J/K row is a fault flag like PASS (X.9) |
| The pairing and the bridge plane on cores of the run's width | a tolerance of 1.0 finds no middle between K cores of radius 0.79; at 1.58 the middle runs into the arms and its normal drifts | the smallest tolerance that finds a middle; the normal from the port pairs; circles of radius 1.5 (X.4 (c), (d)) |
| A bridge of two K lines | its middle is of class $k \cdot k = -1$ or $k \cdot k^{-1} = 1$; with a plane that asks I the history reads no label (NOT SETTLED) on S1, S2 and S1u at both spacings; asking $-1$ or 1 it reads BRIDGE | BRIDGE on a K/K pair asks $-1$ or 1 (X.9); the scoring of X.10 |
| HANG on a breathing plateau | a hang that stops near $t = 3$ and breathes by 0.02 or 0.05 puts its least distance in the last 2 by chance and reads APPROACHING (no label) under part E's rule; under the fold's rule, HANG; a true approach to the end still reads APPROACHING | APPROACHING only if the last 2 fall more than 0.15 below the earlier minimum (X.9) |
| W4: every word through the reader design, in the geometry of every crossing row | X.9 tabulates it, with the speed and time limits of each word | the words not reachable on a row are listed before the go |
| RC, BC, the drift of the record scaled to each row | RC as S.3; BC: the construction differs from the boosted formula by 0.18 to 0.28 of the boost's change in the core's tube, 1.00 without contraction; the record's drift scaled by $(\omega_{\max} \Delta t)^{4.8}$: $1.7 \times 10^{-2}$ to $2.6 \times 10^{-2}$ of the energy released | RES of X.3; control BC; the drift bound $5 \times 10^{-2}$ of the largest kinetic energy (X.8) |

**Limits.** (1) The action is the one the author accepted for this test, with toy parameters, on two spacings per δ: a word holds on this lattice action; it is not a continuum limit. (2) One geometry: perpendicular skew lines, a symmetric approach along their common normal, zero offset. (3) The J line is the relaxed J structure; the word reads its K-named core against the K line (which do not commute: their axes are orthogonal), and the ring is read beside the word; what an unrelaxed J line would do is not read. (4) Every word is read in a ball of radius $24 - t$ up to $t = 19$ or the earlier end of X.9; an outcome that settles later is not seen. (5) The boost of a relaxed pair is a construction: control BC shows it reproduces the boost of one line near its core, and control M that one relaxed line moves at the imposed speed; on a pair, the far field of each line on the other's side of the gap is moved with the other line, no control has a known answer for that, and only the print of $E(0)$ against its value at rest watches it. (6) At δ = 0.32 only the slow speed runs by default. (7) The real symmetric $3 \times 3$ tensor only; nothing here is the evolution of the verified $4 \times 4$ Lagrangian of the canonical (§ 2 of [`m5_theory_canonical.md`](../m5_theory_canonical.md)). (8) The reachability of the words was shown on synthetic core sets with rings and lines of the record's radii, not on fields of the action.

**Definition of done.** Every control of X.7 met or recorded as not met with its cost applied; every row of X.8 run to its end or recorded with its end word; every crossing row with one word of X.9 or "no label" with the rule that withheld it, and every J/K row with its ring read; OW62-E1 scored or "not scored" by X.10; the findings embed the closest approach of the cores against time, the core sets at the snapshots that establish each word, and the energy series; a numbers check on a different model and an adversarial audit in a fresh context with a neutral brief; `check-docs --changed` clean.

### X.2 The action with its time part, the gaps, the step

The action of S.2 with the time part of [M5.47](m5_47_task_details.md) § 1, coded in [`m5_47_evolve.py`](../scripts/m5_47_evolve.py) (`Field`, `RK4`, `stage`), unchanged:

```math
S = \int dt \ h^3 \sum_n \Big[ L_1 \lVert \dot M \rVert^2 + \kappa \sum_i \lVert [\dot M, \partial_i M] \rVert^2 - L_1 \sum_i \lVert \partial_i M \rVert^2 - \kappa \sum_{i \lt j} \lVert [\partial_i M, \partial_j M] \rVert^2 - v \sum_{k=1}^{3} \big( \mathrm{tr} \ M^k - c_k \big)^2 \Big]
```

the classical fourth-order Runge-Kutta scheme on $(M, p)$, $p = \partial T / \partial \dot M$, the outer shell held. The density is invariant under boosts with speed 1, term by term, so a straight line's transverse wave speed is 1 for every class and δ (part E, E.6). The adjacent gaps of the vacuum are 0.68 and 0.32 at δ = 0.32, 0.5 and 0.5 at δ = 0.5; the squared masses of the amplitude branches: 2.4601, 51.748, 495.92 and 3.5705, 43.341, 538.51. **The step.** At $\Delta t = 0.02$, $\omega_{\max} \Delta t$ is 0.484 and 0.500 at δ = 0.5 ($h$ = 0.5, 0.375) and 0.502 and 0.525 at δ = 0.32 ($h$ = 0.3, 0.25); basis: M5.47 met its control of energy, K11, at $h = 0.25$ and $\Delta t = 0.02$ (Ub, Ud), and its control of the step, K10, at $h = 0.5$. Every row runs at $\Delta t = 0.02$ (the rows of control D at 0.01); a row at $h = 0.2$ at 0.019.

### X.3 RES for moving lines, the spacings, the fallback

RES applies to every relaxed line of stage X: $r_c \ge h$, with $r_c$ read by (l) of S.3 about the line's own tracked axis in its planes (the cores; the band is printed only). **The reading for a moving line (EQ1; default: contracted).** A line that moves at speed $u$ has its core contracted along the motion by γ, and the rule reads $r_c / (\gamma h) \ge 1$; at rest, γ = 1. The contracted reading is the plan's: the author's reason (a core the lattice does not resolve costs nothing) concerns the width the lattice sees, which for a moving core is the contracted one; their words name no contraction.

| δ | Spacing | Core At Rest | Core, u = 0.3 | Core, u = 0.6 |
| --- | --- | --- | --- | --- |
| 0.5 | 0.5 | 1.44 | 1.37 | 1.15 |
| 0.5 | 0.375 | 1.92 | 1.83 | 1.54 |
| 0.32 | 0.3 | 1.12 | 1.07 | 0.90 |
| 0.32 | 0.25 | 1.35 | 1.29 | 1.08 |
| 0.32 | 0.2 | 1.69 | 1.61 | 1.35 |

**The spacings.** δ = 0.5: 0.5 and 0.375 under either reading. δ = 0.32 at rest and u = 0.3: 0.3 and 0.25. δ = 0.32 at u = 0.6: 0.25 and 0.2 (contracted) or 0.3 and 0.25 (at rest); not in the default list (EQ1).

**The fallback at δ = 0.32 (registered).** At $h = 0.3$ and u = 0.3 the record's ratio is 1.07, inside the reader's bias. RES is read on the relaxed seeds PJK32, PKK32, L-J32 and L-K32 at 0.3 before any dynamics from them. If it fails there, the rows of δ = 0.32 at 0.3 are not run, and the same rows run at 0.2 beside those at 0.25, queued after every row of δ = 0.5. What the run then tells the author about unequal gaps: (a) RES met at 0.3: the word of X1 from 0.3 and 0.25; (b) RES not met at 0.3, the fallback ends: the word from 0.25 and 0.2; (c) the fallback cut by the cap or its gate not met: X1 reads no label (UNRESOLVED or CUT), and the run reports for unequal gaps only stage S, the relaxed structures and the reads of X1 at 0.25, printed without a word.

### X.4 The readers of the crossing

The new readers are code in `m5_63_x_reads.py` (X.13), run under `--selftest` before any row. (a), (j), (k) and (l) are those of S.3.

**(b) The typed core set, the ring object, the graph, the ports.** A core node is of **K kind** if its upper gap $\lambda_3 - \lambda_2$ is below $g_{\ast}$, whatever its lower gap, and of **I kind** otherwise. A line crossing the band keeps its axis nodes in the K kind and stays one connected line (typing by the smaller gap cuts it). **The ring object** (J/K rows): at $t = 0$, the 26-connected components of I-kind nodes that hold a node between $R_{\mathrm{in}} - 0.5$ and $R_{\mathrm{out}} + 1.0$ from A's seeded axis (read on the relaxed seed); later, the I-kind components that meet the previous ring object dilated by one node (the ring moves at most 0.15 per snapshot). **The graph of the crossing** is the set of core nodes in the ball about the box center of radius $\rho(t) = H - 3 - t$, the ring object removed; an I-kind object that joins the ring is read as ring (a limit). **Ports (part E's rule, on that graph):** the 26-connected clusters within $1.5 h$ of the ball's surface, named by the dominant one of the $x$ and $y$ coordinates of their centroid (x+, x−: A; y+, y−: B). A component holding a port is *mixed* if it holds a port of each line, a *strand* of a line if its port names are exactly that line's two. The lines touch at the first snapshot at which a component is mixed (on a J/K row, the contact of the K line with A's core, not with the ring).

**(c) The pairing.** On a mixed component holding all four names (ports of one name merged), the geodesic distances inside the graph between its ports give the sums of the three pairings, $s_1 \le s_2 \le s_3$; the least is the junction pairing; $m = (s_2 - s_1)/2$. The middle segment is the longest run of one geodesic of the second pairing whose nodes lie within a tolerance of the other: the smallest value, from 1.0 in steps of $h$ up to $2 r_c$ of the row's K line (1.58 at δ = 0.5, 1.0 at δ = 0.32), at which a middle is found.

**(d) The separating-plane reads.** BRIDGE: the plane through the midpoint of the middle segment, normal to the line joining the centroids of the two port pairs of the junction pairing. TETHER: the horizontal plane at mid-height between the lines' heights of (e). Circles of radius 1.5, 2, 3, 4 and 5 (capped at $\rho(t) - 1$) about the box axis (TETHER) or the midpoint (BRIDGE); the class on the largest valid circle; the piercing strands and their classes on circles of radius 1.0 printed.

**(e) The tracks, the distance, the order (K-kind nodes).** In a plane across a line (A: $x = c$; B: $y = c$), the line's point is the centroid of the K-kind nodes within 1.0 of its previous point, weighted by $g_{\ast}$ minus the upper gap; at $t = 0$ the previous point is the seeded one. The heights $z_A$, $z_B$ are means over the planes $c = \pm 2, \pm 3, \pm 4$, the order the sign of $z_A - z_B$; $d(t)$ is between the tracked points of A in $x = 0$ and of B in $y = 0$, read until the touch, so that $d_{\min}$ is the closest approach of the cores. The tracks in the planes $\lvert c \rvert \ge r_c(\mathrm{other\ line}) + 1.5$ continue after the touch (the other line's core does not reach them) and feed the prints.

**(f) The class of a line (changed at the third fold).** A in the planes $x = \pm 4$; B in the planes $y = \pm c_B$, $c_B = R_{\mathrm{out}}(A) + R_{\mathrm{out}}(B) + 2$ read on the relaxed seed (7.62 at δ = 0.32 and 6.57 at 0.5 on the record), which A's ring does not reach (it lies within $R_{\mathrm{out}}(A)$ of A's axis). The class on the circle about the tracked point of radius $R_{\mathrm{out}} + 1.0$ of that line. Read at $t = 0$ and at the latest snapshot, at or before the reference snapshot of X.9, whose ball holds the circle with a margin of 1; the time used is printed. Printed beside: the classes on circles of radius 1.0 and 1.5.

**(g) Speeds, (h) labels, (i) energy (part E, unchanged).** The speed of a moving line is the least-squares slope of its height against time; the speed of a pulse along a line the slope of its position $\sum x \ y_c^2 / \sum y_c^2$ over $1 \le t \le 7$; labels by the non-degenerate eigenvalue printed; $E = T + U$, the drift $\max_t \lvert E(t) - E(0) \rvert$.

**(m) The boost of a relaxed field (X.6).**

**(r) The ring read (a print, never a word).** At every snapshot, in A's planes $x = \pm 2$: INTACT if the ring object's cross-section encloses A's tracked point in both planes, OPENED otherwise, GONE if the ring object is empty, NOT READ where the cross-section reaches the ball's surface (at δ = 0.32 from about $t = 18.35$ for an intact ring at its seeded height). B's position against it, from B's tracks in the planes $y = \pm (r_c(A) + 1.5)$ (inside the ring, away from A's core): INSIDE, IN THE BAND, OUTSIDE. Printed at the touch, at the reference snapshot and at the last snapshot at which the ring is read. **What the ring is, by the branches.** Inside the ring the eigenvector on A's axis carries the lowest eigenvalue, so A's core is named K there; the axis of a K line carries the middle eigenvalue there, so the K line is named J. The ring is where these names change; it carries no holonomy of its own (H9: the same rotation on both sides), and A's core and the K line, with orthogonal axes, do not commute inside the ring or outside it.

### X.5 What the word of stage S does (EQ2, default)

If the word of stage S at a δ is PIECE LEFT and, at both spacings, both tilted ends lie below the twin by more than $10^{-6}$ of its $U$, the J line of the rows L and of the J/K pairs at that δ is seeded with the tilt $\varepsilon = 0.1$ of S.4 (applied about A's axis, the bump in its own distance and along its own length), and every J/K row is reported as a crossing of "the J structure relaxed from a seeded tilt". Otherwise it is seeded untilted, and the crossing is of the symmetric relaxed J structure the author named. A tilted start that leaves a localized I piece has, in the typing of (b), a K-kind core read by the words and an I-kind piece, read as ring only if it lies in the annulus that seeds the ring object; no history of W4 holds such a piece (a limit).

### X.6 The seeds: single lines, relaxed pairs, the boost

**The pair, as in part E.** Line A along $x$ at $y = 0$, $z = +d_0$, class $a$; line B along $y$ at $x = 0$, $z = -d_0$, class $b$; each angle in its own half-space with an image line, the core blend with $r_s = 0.6$, $M = R_A R_B D' R_B^{\mathsf T} R_A^{\mathsf T}$ (part E, E.5; `pair_M` in [`m5_62_e_seeds.py`](../scripts/m5_62_e_seeds.py)), relaxed directly from this analytic seed (a composition of relaxed single lines by half-spaces would cut the ring at δ = 0.32). **The heights (the plan's choice):** a gap of about 3.4 between the core sets, the ring included, from the record's outer edges.

| Pair | δ | $d_0$ | Lines Apart | Outer Edges In The Record (A, B) | Gap Between Core Sets |
| --- | --- | --- | --- | --- | --- |
| J/K | 0.5 | 4.0 | 8 | 3.78, 0.79 | 3.43 |
| J/K | 0.32 | 4.5 | 9 | 5.28, 0.34 | 3.38 |
| K/K | 0.5 | 2.5 | 5 | 0.79, 0.79 | 3.42 |
| K/K | 0.32 | 2.0 | 4 | 0.34, 0.34 | 3.32 |

The cores meet near $t$ = 10.7 (Q1), 5.3 (Q2), 13.7 (X1), 5.7 (S1), 2.9 (S2) and 5.5 (S1u) if the lines do not slow.

**What is held, the relaxation, the gate.** The outer shell, at the analytic seed; L-BFGS-B as S.4, with the end words CONVERGED (gate $\max \lvert \partial U / \partial m \rvert / h^3$ at most $10^{-3}$ at the stop), CAPPED (10000 iterations), ABNORMAL (any other stop); the tighter gate of stage S serves its symmetry and energy reads, which stage X does not make. The seed gate at the end of the relaxation: (i) each line's height, the mean of its tracked points in its planes $\pm 4$, $\pm 6$, $\pm 8$, within 0.5 of $\pm d_0$; (ii) the least distance between a core node of A, the ring included, and one of B at least 2.0; (iii) RES for both lines with the γ of each row. A seed that fails reads SEED MOVED, SEED TOUCHING or UNRESOLVED, and its rows read no label for that reason. **The fallback of gate (ii):** a J/K pair that fails (ii) alone is relaxed once more with $d_0$ raised by 0.5 (PJK50+, PJK32+); if it fails again, SEED TOUCHING. The ring is out of the port graph, so a larger ring changes no port (W4: outer edges 5.6 and 6.2 at heights 4.5 and 5.0 read HANG at both spacings), and reader (f) reads B's class in planes placed by the relaxed ring's own $R_{\mathrm{out}}$.

**Single lines (rows L).** The same construction with the other line absent, half-width 18, for the rows M and their stepper controls; a J line seeded as X.5 decides.

**The boost (reader (m)).** For each line its slab is the set of heights within $S = R_{\mathrm{out}} + 0.5$ of its axis (on the rest field). A continuous, increasing map $Z(z)$ has slope γ on each slab, mapped onto itself about the line's axis, is fixed at the two faces, and is linear between those pieces;

```math
M(0, x, y, z) = M_{\mathrm{rel}}(x, y, Z(z)) , \qquad \dot M(0) = - v(z) \, \partial_z M(0) \ \tau(x)
```

with $v = -u$ on A's side and $+u$ on B's side of the middle of the gap between the slabs (a half-cosine switch of width 1), $\tau$ the taper of part E, cubic interpolation along $z$. A boost that leaves less than 1.0 between the contracted slabs reads BOOST NOT BUILT. For a row M: $v$ uniform. Printed: $E(0)$ in the slab $\lvert x \rvert \le 6$ against γ times its value at rest, and the kinetic energy outside both slabs as a share of $T(0)$.

**Memory.** An L-BFGS-B chain with memory 20 keeps about 46 copies of the field of $6 N^3$ doubles: about 23 GB at $N = 217$, 13 GB at 181, 7 GB at 145, 44 GB at 271; a dynamics row about ten copies. Rule: at most two chains with $N \ge 181$ at a time, none of them beside a third process with $N \ge 181$; a chain at 271 alone among processes of $N \ge 181$.

### X.7 The controls of the crossing

The rules of S.5 hold (try cap, development inputs, failing inputs). Inputs like the run: the controls of the words run in the geometry of every crossing row at its two spacings, with every share of the speed kept after the contact. Narrow gates: each control gates the rows of its δ, class, speed or seed; only K-REC and V gate every dynamics row.

| Control | Input | The Answer It Must Return | An Input That Fails It | It Guards |
| --- | --- | --- | --- | --- |
| The controls of S.5 | at every spacing of the rows | as S.5 | as S.5 | as S.5 |
| H2, H3, H4, H6, H7, P1, W1, W2, S | the inputs of part E, E.7, at every spacing of the rows | the answers of part E (E.17), W1 under the configurations of X.9 | the failing inputs of part E; H3's is a wrong class or INVALID | as in part E |
| TY, the typing | the stored end fields of the twelve relaxed lines of part E | K lines K-kind only, I lines I-kind only, J lines one K-kind core and one I-kind ring | typing by the smaller gap on a K line crossing a band: the line cut in two | reader (b) |
| F, the class planes | the stored J ends at both δ and both spacings, the ring as stored and scaled by 1.1 and 1.2 about A's axis, B's circle composed in at every height 0.5 to 8 below A | B's circle valid at every height in the planes of (f) (plan time: valid at all) | the planes $y = \pm 4$: invalid within 4.75 of A at δ = 0.32, and within 2.75 or 3.75 for the larger rings at 0.5 | reader (f), the precondition |
| W4, the words in the geometry of the rows | synthetic histories of typed core sets for every crossing row at its spacings, the box 27, the ball $24 - t$, the heights of X.6; the lines keep a share $f$ = 1, 0.5, 0.25 of their own approach speed after the contact, or stop; rings intact or opened | the words of the table of X.9, the same at both spacings | the first fold's reader: no label on S2's free pass and elastic rebound and on Q2's elastic rebound; the bridge plane asking I on K/K: no label | every word of X.9 |
| W5, the tracker near a ring | a K line stopped 0.3 short of the ring, X1 geometry, both spacings | the tracked distance within 0.15 of the true one (plan time: 0.043 and 0.027) | the tracker on all core nodes: off by 1.82 and 1.83 | $d$, the order, every word of the J/K rows |
| BC, the boost | the analytic J and K line alone (part E, E.5), both δ, u = 0.3 and 0.6, every spacing: the construction of X.6 against the boosted formula | in the tube of radius 1.5 about the axis, the L2 difference of the fields at most 0.35 of the boost's change, and of the rates at most 0.35 (plan time: 0.18 to 0.28; 0.06 to 0.29) | the construction with γ = 1: 1.00 | the moving rows of its δ, class and speed |
| K-REC | the job E1 of M5.47 on its input of record through the task's control path | drift over the starting $T$ $8.02 \times 10^{-8}$ at 0.015, $2.42 \times 10^{-6}$ at 0.03, ratio 30.1; return $4.18 \times 10^{-6}$, gain 29.6; each within 1 percent | a force 1 percent off the gradient | every dynamics row |
| V | the vacuum job of part E at both δ | every branch within 1 percent of $\hat k^2 + m^2$ | the masses of δ = 0.05 | every dynamics row |
| K0 to K3 | the crop of each relaxed seed: its central cube of $2 \ \mathrm{round}(W / h) + 1$ nodes, $W$ = 10 (δ = 0.5), 11 (δ = 0.32), its shell held at the relaxed values | as M5.47 § 4 | a force 1 percent off the gradient (part E: $1.0 \times 10^{-2}$ against $10^{-12}$) | the rows from that seed |
| K4, K5 | E1 on the crop, $T_0 = 0.01 \ U_{\mathrm{crop}}(0)$, steps 0.03 and 0.015, then run back | drift at most $10^{-4} \ T_0$, ratio 12 to 48; return at most 1 percent of the turn, gain at least 8 (basis: M5.47's record on its relaxed input, $8.0 \times 10^{-8}$) | the analytic J/K seed of part E (record: $9.81 \times 10^{-2}$; return 0.787) | the rows from that seed |
| Z | the crop at rest, length 10 | the largest $T(t)$ at most $10^{-2}$ of $T_{0.3}$, the kinetic energy of the boosted start at u = 0.3 from the same seed summed over the crop | the analytic J/K seed of part E | the rows from that seed |
| Z2, the rest rows | Q0 and X0 over the full window | the drift at most $10^{-4} \ U(0)$; the largest $T(t)$ at most $10^{-2}$ of $T_{0.3}$ on the full box; $\lvert d(t) - d(0) \rvert \le 0.15$ | an unrelaxed seed | the J/K words of that δ and spacing |
| C, the speed | rows P and P0 on the relaxed K line, each δ and spacing | P: within 0.03 of 1; P0: off by more than 0.03 | P0 within 0.03 of 1 | the crossing rows of that δ |
| M, one moving line | rows M | speed within 3 percent of $u$ over $0.5 \le t \le \min(2.5 / u, 8)$; the energy outside a tube of radius $R_{\mathrm{out}} + 2$ at the end, over $T(0)$, printed, flagged above 0.2 | lattice pinning | the crossing rows of that δ, class, speed, spacing |
| B, the box | Q2b and X1b: the start of Q2 and X1 cropped to half-width 21, its shell held | in the ball $21 - 3 - t$, $\max \lvert \Delta M \rvert \le 10^{-6}$ for $t \le 10$ | a signal faster than 1 | every crossing word of that δ |
| D, the step | Q2h, X1h (step 0.01) against Q2, X1 | drift at least 8 times smaller; the same word; $d_{\min}$ within 0.15 | a drift that does not fall with the step | the J/K words of that δ |
| T, two thresholds | every crossing row at $g_{\ast}$ and $0.7 \ g_{\ast}$ | the same word | a word set by the threshold | that row's word |

A force slightly off the gradient of the reported energy is caught by K0 and K-REC, not by the drift bound. Order: the reader controls, K-REC and V; K0 to K5 and Z on each seed before dynamics from it; C, M and B before the rows they gate; D, T and Z2 read from the rows.

### X.8 The rows of the crossing

**Relaxed seeds.**

| Row | δ | Pair Or Line | $d_0$ | Box ($N$ at the two spacings) |
| --- | --- | --- | --- | --- |
| PJK50, PKK50 | 0.5 | J/K, K/K | 4.0, 2.5 | 27 (109, 145) |
| PJK32, PKK32 | 0.32 | J/K, K/K | 4.5, 2.0 | 27 (181, 217) |
| PJK50+, PJK32+ | 0.5, 0.32 | J/K, only if gate (ii) alone fails | 4.5, 5.0 | as above |
| L-J50, L-K50 | 0.5 | J at $+4.0$, K at $-4.0$ | | 18 (73, 97) |
| L-J32, L-K32 | 0.32 | J at $+4.5$, K at $-4.5$ | | 18 (121, 145) |

**Calibration rows** (step 0.02): P, a pulse $f(x) = e^{-(x + 4)^2 / 4.5}$ on the relaxed K line through the center (as part E), at δ = 0.5 on the stored R-K50-050 and R-K50-0375 and at δ = 0.32 on R-K32-030 and R-K32-025 of stage S (half-width 12, $t \le 8$); P0, P with the commutator term of the time part removed, at δ = 0.5, $h = 0.5$ and δ = 0.32, $h = 0.3$; M, one relaxed line alone boosted (half-width 18, $t \le 10$): J and K at u = 0.3 and 0.6 at δ = 0.5, J and K at u = 0.3 at δ = 0.32, both spacings (12 rows).

**Crossing rows** (box 27, $t_{\mathrm{end}} = 19$, ball radius 5 at the end; $\Delta t = 0.02$; snapshots of the ball every 0.25 in float32, the full field at $t$ = 0, 9, 19).

| Row | δ | Pair | u | Spacings | Purpose |
| --- | --- | --- | --- | --- | --- |
| Q1, Q2 | 0.5 | J/K | 0.3, 0.6 | 0.5, 0.375 | equal gaps |
| Q0 | 0.5 | J/K | 0 | 0.5, 0.375 | the rest row (Z2) |
| S1, S2 | 0.5 | K/K | 0.3, 0.6 | 0.5, 0.375 | same class (OW62-E1) |
| Q2h, Q2b | 0.5 | J/K | 0.6 | 0.375 at step 0.01; 0.5 cropped to 21, $t \le 10$ | controls D, B |
| X1 | 0.32 | J/K | 0.3 | 0.3, 0.25 | unequal gaps |
| X0 | 0.32 | J/K | 0 | 0.3, 0.25 | the rest row (Z2) |
| S1u | 0.32 | K/K | 0.3 | 0.3, 0.25 | same class, printed |
| X1h, X1b | 0.32 | J/K | 0.3 | 0.25 at step 0.01; 0.3 cropped to 21, $t \le 10$ | controls D, B |

**The fallback rows of X.3** (only if RES fails at 0.3): PJK32, PKK32, L-J32, L-K32 at 0.2 ($N$ 271, 181), their crops, M at 0.2, P and P0 on a new R-K32-020, X1, X0, S1u at 0.2 ($\Delta t = 0.019$), beside the rows at 0.25; X1b moves to 0.25. **Rows with the answer to EQ1:** at rest, X2 and S2u (δ = 0.32, u = 0.6) at 0.3 and 0.25 with rows M at u = 0.6; contracted and asked, the same at 0.25 and 0.2 with L, M, the pairs and X2h at 0.2. Added rows run only after W4 has run on their geometry.

**How a row ends.** COMPLETE, DRIFT, NON-FINITE, "not run" (gated), CUT (cap), as part E; relaxations as S.4. **The drift bound.** A moving row: the drift at most $5 \times 10^{-2}$ of $T_{\max} = \max_t T(t)$. Basis: on the analytic seed of part E the drift at step 0.015 and spacing 0.5 was $3.0 \times 10^{-3}$ (δ = 0.32) and $4.8 \times 10^{-3}$ (δ = 0.5) of the energy released, with an order of 4.8; scaled by $(\omega_{\max} \Delta t)^{4.8}$ to each row, $1.7 \times 10^{-2}$ to $2.6 \times 10^{-2}$ of the energy released, which is below $T_{\max}$, so a row that conserves as the stepper did on its own large-amplitude record passes with a margin of at least 1.9; control D guards the bound. A rest row: at most $10^{-4} \ U(0)$.

### X.9 The words of the crossing

Snapshots every 0.25; the window $W = 1.5$ (seven snapshots); every threshold is the plan's choice unless a basis is named. The configurations and words are read on the graph of (b).

**The end of the read.** A history is read to $t_{\mathrm{read}}$, the last snapshot before the first one at which a tracked line has $\lvert z \rvert + r_c + 2 \ge \rho(t)$, or to $t_{\mathrm{end}} = 19$; $t_{\mathrm{read}}$ replaces $t_{\mathrm{end}}$ below and is printed. Basis: W4 (S2's free pass at u = 0.6: the condition first holds at 15.0, so $t_{\mathrm{read}}$ = 14.75).

**The precondition (CLASSES KEPT).** By (f), at $t = 0$ and at the reference snapshot (the first touch; without a touch, the snapshot of least $d$): on both planes of each line, the class on its outer circle is the seeded far class (J for A of a J/K pair, K otherwise), valid. Otherwise no label, CLASS LOST BEFORE CONTACT (or BEFORE THE CLOSEST APPROACH).

**The configurations of a snapshot.**

| Configuration | Rule |
| --- | --- |
| BRIDGE | exactly one mixed component holding all four names; cross pairing with $m \ge 0.5$; its separating plane reads, valid, the class of the product of the pair's classes: I on a J/K pair; $-1$ or 1 on a K/K pair; every other port-holding component is a strand |
| BRIDGE, CONTINUED | exactly one port-holding component holding two ports, or exactly one mixed component holding two ports with every other a strand; its plane reads as BRIDGE asks |
| TETHER | exactly one mixed component holding all four names; the order reversed; the horizontal plane reads $-1$, valid; every other port-holding component is a strand |
| RECONNECT | at least one mixed component; every mixed component holds exactly one x and one y port; every other port-holding component is a strand |
| RECONNECT, CONTINUED | no component holds two ports of one line (true also when no port is left) |
| APART, KEPT | no mixed component; every port-holding component is a strand; all four names held; the order kept |
| APART, REVERSED | the same, the order reversed |

**The words, read from the history to $t_{\mathrm{read}}$.**

| Word | Rule | Fails When |
| --- | --- | --- |
| HANG | the lines never touch; APART, KEPT at every snapshot; not APPROACHING | the lines touch; or APPROACHING: the least $d$ over the last 2 lies more than 0.15 below the least $d$ before them (basis: W2) |
| REBOUND | after the touch, the first window of APART, KEPT, and the same at every later snapshot | a later snapshot in another configuration (UNSETTLED) |
| BRIDGE | after the touch, the first window that starts with BRIDGE and holds BRIDGE or BRIDGE, CONTINUED, and the same later | as above |
| TETHER | after the touch, the first window of TETHER, and the same later | as above |
| RECONNECT | after the touch, the first window that starts with RECONNECT and holds RECONNECT or RECONNECT, CONTINUED, and the same later | for J/K: no label, flagged (the classes do not commute) |
| PASS | after the touch, the first window of APART, REVERSED, and the same later | for J/K: no label, flagged (the classes do not commute) |
| no label | NOT SETTLED, two words at the first window, UNSETTLED, a failed precondition, seed gate, RES or control, APPROACHING | |

Only the first window after the touch counts. On a J/K row the word reads A's core and the K line (orthogonal axes: they anticommute), and the ring read of (r) is printed beside it.

**Reachability, row by row (W4).** Synthetic histories of typed core sets through this design: the box 27, the ball $24 - t$, the heights of X.6, the record's core radii and rings; $f$ is the share each line keeps of its own approach speed after the contact (at a share of the closing speed, windows open later: the audit read S2's quarter-speed pass at 14.0). Every history read the same word at both spacings except where stated. The time is the opening of the first window.

| Word | Reachable On (First Window) | Not Reachable On, And Why |
| --- | --- | --- |
| HANG | every moving row, the K line stopped outside the ring or inside it; Q0 and X0 when nothing moves; a breathing plateau | |
| REBOUND | Q1 at $f$ = 1 to 0.25 (12.0 to 14.0); Q2 (6.0 to 7.0); X1 (15.0 to 16.5); S1 (6.75 to 8.25); S2 (3.5 to 4.25); S1u (6.75 to 8.25) | |
| PASS (K/K word) | S1 at $f \ge 0.5$ (11.0, 13.75); S2 at $f \ge 0.25$ (5.5 to 9.5); S1u at $f \ge 0.25$ (8.0 to 11.25) | S1 at $f$ = 0.25: apart only after $t_{\mathrm{read}}$ |
| PASS and RECONNECT (J/K flags) | PASS: Q1 at $f$ = 1 (16.0), Q2 at $f \ge 0.25$ (8.0 to 12.0), X1 at $f \ge 0.5$ (16.25, 17.5); RECONNECT: Q1 (11.75, 12.0), Q2 (6.5), X1 (14.25) | the PASS flag on Q1 at $f \le 0.5$, X1 at $f$ = 0.25 |
| TETHER | Q1 (16.0), Q2 (8.0), X1 (16.25), S1 (11.0), S2 (5.5), S1u (8.0): the lines stopping 2 apart after the cores cross | a pair whose cores cross too late for a window by $t_{\mathrm{read}} - 1.5$ |
| BRIDGE (I middle, J/K) | X1 (13.75), ring intact or opened; Q1 (10.75) and Q2 (5.5) when the ring opens at the contact | Q1 and Q2 with the ring intact: the result depends on how high the bridge forms (at the midplane: BRIDGE at 0.5, no label at 0.375, so no word; a bridge 0.75 below A read BRIDGE at 0.375 in the audit's construction): not settled |
| BRIDGE ($-1$ or 1 middle, K/K) | S1 (5.75), S2 (3.0), S1u (5.5) | |
| RECONNECT (K/K word) | S1 (6.75 to 13.0), S2 (3.75 to 6.5), S1u (5.75), the corners separating at speeds from 0.9 down to a quarter of the approach | |

**When a word stands.** The same word at both spacings and both thresholds (T); COMPLETE at both spacings; the seeds' gate, K0 to K5 and Z at both spacings; RES with the row's γ; C, M, BC and B of the row's δ; for J/K, D and Z2. Otherwise no label with the rule that withheld it.

**Printed beside every word.** $d(t)$ and $d_{\min} / r_c$ of the cores (beside the document's 5 to 6); the touch time and $t_{\mathrm{read}}$; the ring read; the classes of (f) and the inner reads; the separating-plane class, radius, strands and their classes; the word of stage S and the energies against the twin; $E$, $T$, $U$, $T_{\max}$ and the drift; the rest row's word; for Q1, Q2 the word of X1 beside.

### X.10 The author's words and the score

The author registered no numbered prediction and no probability for this run. One sentence states an outcome and is scored.

| # | The Author's Words | Met | Not Met | Not Scored |
| --- | --- | --- | --- | --- |
| OW62-E1 | "Include a same-class pair as a control: it should reconnect." | RECONNECT stands for S1 and for S2 (δ = 0.5) | any other word stands for S1 or S2: HANG, REBOUND, PASS, TETHER or BRIDGE | no word stands on either row, or RECONNECT stands on one and nothing on the other |

**A departure from the table the author accepted (EQ4).** The table of part E (E.10), which the author asked on 2026-11-29 to "keep registered as stated", put TETHER and BRIDGE on a same-class row under "not scored". A tether or a bridge of two K lines means that the pair did not reconnect, so the default counts every standing word other than RECONNECT as a miss; and the reader of part E could not read a K/K bridge at all (its plane asked I, where a K/K middle is $-1$ or 1), which would have turned a miss into "not scored". The two speeds are the plan's choice, so "met" asks the word at both. S1u (δ = 0.32) is printed beside, not scored (EQ3). Every outcome of the table can be reached (W4).

**Reported, not scored.** The two cases of capstone 5.0 beside the words of Q1, Q2 and X1, with $d_{\min} / r_c$ beside the 5 to 6 of the native test, whose core radius the passages read do not define; the context of 2026-11-29 (a crossing of J and K "leaves a −1 tether"; "A HANG or TETHER word would therefore be informative, not only a miss") beside the same words, with the ring read.

### X.11 Registered expectations of stage X

| # | Expectation | Confidence | Contradicted By |
| --- | --- | --- | --- |
| EX3 | every pair seed passes the gate of X.6 | 70 percent | any SEED MOVED, SEED TOUCHING or UNRESOLVED |
| EX4 | K4, K5 and Z are met on every relaxed seed | 75 percent | any of them not met |
| EX5 | control C is met with the pulse speed within 0.01 of 1 at both δ | 80 percent | a speed off by more, or C not met |
| EX6 | OW62-E1 is met | 40 percent | not met or not scored |
| EX7 | no J/K row reads PASS or RECONNECT (the flags) | 90 percent | either flag on a J/K row |
| EX8 | at least one of Q1, Q2 has a word that stands | 50 percent | no label on both |
| EX9 | TETHER stands for at least one of Q1, Q2, X1 | 15 percent | none |
| EX10 | on at least one of Q1, Q2, X1 the ring read, at the last snapshot it is read, prints the K line INSIDE an INTACT ring | 35 percent | no such row |

### X.12 Open to the author

The scope is the author's answer of 2026-11-30; these questions are where it leaves a choice, or where the plan departs from a rule they accepted. Each default lets the run proceed.

| # | Question | Default |
| --- | --- | --- |
| EQ1 | Your rule, "every core spans at least about two spacings": do you read it on a core at rest, or on a core moving with its line, contracted along its motion by γ (1.25 at u = 0.6)? Contracted (our default: a moving core's width on the lattice is the contracted one): unequal gaps at u = 0.6 need spacings 0.25 and 0.2 (about 64 times the largest row of M5.47 more in node-steps, and relaxations on boxes of 271 nodes a side), which we leave out unless you ask. At rest: they run at 0.3 and 0.25 (about 19 times that row more). δ = 0.5 runs at 0.5 and 0.375 either way. | contracted; δ = 0.32 at u = 0.3 only |
| EQ2 | If the static row reads PIECE LEFT at a δ with the tilted state lower in energy, cross from that tilted relaxed state, or from the symmetric J structure you named? | the tilted relaxed state, reported as such (X.5) |
| EQ3 | OW62-E1 names no δ. Score it on the same-class pair at δ = 0.5 (both speeds), with the slow pair at δ = 0.32 printed beside? | yes |
| EQ4 | On 2026-11-29 you kept OW62-E1 "registered as stated", with TETHER and BRIDGE on a same-class row under "not scored". We would count every standing word other than RECONNECT as not met (a tether or a bridge of two K lines did not reconnect), and read a K/K bridge by its middle of class $-1$ or 1. Accept, or keep the table as accepted? | count them as not met (X.10) |

### X.13 Faults, blindspot pass, consumers, research body

**Faults, each as a rule here.** The faults of part E as in S.9, and: the stepper's controls on an analytic seed far from rest (the controls on crops of the relaxed seeds, Z, Z2 and K-REC); controls on inputs unlike the run (W4 and W5 in the geometry of the rows, with speeds kept after the contact; RC at every spacing; F on the stored ends with larger rings); the ring of the J structure in the graph of the cores (the typed graph of (b)); ports on the lateral shell (part E's ports and the end of the read); a class circle placed inside the other line's band (F, X.4 (f)); a physical claim of commuting classes taken from rank names (the branches, X.4 (r)); a scoring table that hid misses (X.10, EQ4); a single gate that could stop every moving row (narrow gates). The rules of part E against the faults of M5.57 and M5.61 stand: every row, box, spacing, step and seed parameter is written before the go, with no random input; one queue file lists every row with its end word.

**Blindspot pass.**

| Family | Where It Lives Here | Guard |
| --- | --- | --- |
| Unvalidated instrument | readers (b) to (f), (m), (r); the typed graph and the ring object; the end of the read; the stepper on relaxed seeds at new spacings | TY, F, W4, W5, BC, K-REC, K0 to K5, Z, V, C, M |
| Artifact read as result | the boost's error read as a crossing; the seed's own relaxation read as motion; the core threshold; the step; a ring read as part of a line; a breathing plateau read as an approach | M and the energy print; Z, Z2, the seed gate; T; D; the typed graph; the rule of APPROACHING |
| A check that cannot fail | B inside the causal window; the PASS and RECONNECT flags on J/K | B named as a guard of the window only; the flags are flags |
| Resolution mistaken for accuracy | RES at δ = 0.32, $h = 0.3$ (1.07 against the reader's bias) | the fallback; two spacings |
| A diagnostic outside its regime | rank names inside a band; class circles near a band; the pairing on wide cores; the bridge plane beside a band | (f) placed by the relaxed ring; (a)'s rule; the smallest tolerance; the normal from the port pairs |
| A word that cannot be reached | the slow rows, the shares of speed kept, the intact ring at δ = 0.5 | the table of X.9 |
| The plan's choices taken for the author's | RES's reading for moving cores; $d_0$; the boost; the gates; Z and Z2; the drift bound; the typing; the end of the read; the scoring of EQ4 | named as the plan's in the findings; X.12 |

**Consumers.** The words of Q1, Q2, X1 with their ring reads, and OW62-E1: the results post on discussion #186, needing every control of X.7 and the audit; $r_c$ and the edges of the relaxed lines: the same post and a later line task (RC, RES); the scorecard cells of M5: only a later ruling of the repository owner.

**Research body.** Scripts `m5_63_x_seeds.py` (the crops, the boost), `m5_63_x_reads.py` (readers (b) to (f), (r), the end of the read, the configurations and words; imports `m5_62_e_reads.py` and `m5_63_s_reads.py` unchanged; TY, F, W4, W5, BC and the controls of part E under `--selftest`), `m5_63_x_run.py` (rows L, the pairs, the controls, P, P0, M and the crossing rows; imports `m5_62_e_run.py`, `m5_47_evolve.py` and `m5_42_eq42.py` unchanged), `m5_63_x_report.py`; summaries `m5_63_x_*.json` in [`../data/`](../data/), snapshots local, plots `m5_63_x_*.png` in [`../plots/`](../plots/).

### X.14 The machine, the size, the cap

**Parallel shape.** Each row and control set one single-threaded process under the shared ceiling of twelve; the stage uses up to ten slots; dependencies: the word of stage S before the J/K seeds; each seed before its crop controls; the controls before dynamics; RES on the seeds of δ = 0.32 before the choice of the fallback; the memory rule of X.6. No GPU (the drift bounds were not shown at float32).

**The size, in classes of record** (default reading; Ud, the largest row of M5.47, is $1.91 \times 10^9$ node-steps).

| Rows | Node-Steps | In Ud |
| --- | --- | --- |
| crossing rows at δ = 0.5 (Q1, Q2, Q0, S1, S2 at two spacings) | $2.06 \times 10^{10}$ | 10.8 |
| Q2h, Q2b | $6.1 \times 10^{9}$ | 3.2 |
| crossing rows at δ = 0.32 (X1, X0, S1u at two spacings) | $4.60 \times 10^{10}$ | 24.1 |
| X1h, X1b | $2.08 \times 10^{10}$ | 10.9 |
| rows M (12), P and P0 (6) | $8.4 \times 10^{9}$ | 4.4 |
| K0 to K5 and Z on 16 crops, K-REC, V | $1.48 \times 10^{10}$ | 7.7 |
| stage X, stepper total | $1.17 \times 10^{11}$ | 61.0 |
| the fallback of X.3, if it runs | $8.4 \times 10^{10}$ more | 43.7 more |
| EQ1 at rest (X2, S2u, M at u = 0.6, at 0.3 and 0.25) | $3.55 \times 10^{10}$ more | 18.6 more |
| EQ1 contracted and asked (the same at 0.25 and 0.2) | $1.23 \times 10^{11}$ more | 64.2 more |

The largest row is X1h ($217^3$ nodes, 1900 steps, 10.1 Ud). Relaxations: eight on half-width 18 and eight pairs on 27 ($N$ 109 to 217), two more pairs if gate (ii) fails, two at 271 if the fallback runs.

**The queue, the cap, the cut order.** (1) The reader controls, K-REC, V. (2) δ = 0.5: rows L and the pairs, their crop controls, P and P0, M, Q2b, S1 and S2, Q0, Q2 with Q2h, Q1. (3) δ = 0.32: rows L and the pairs, RES, their crop controls, P and P0, M, X1b, X0, X1 with X1h, S1u. (4) The fallback, if needed. One wall cap of 48 hours from the go of stage X (the plan's choice). At the cap the rows not finished are cut from the end of the queue: the fallback, S1u, X1 with X1h and X0, the rest of δ = 0.32, Q1, Q2 with Q2h, Q0, S2, S1. A cut row reads CUT, and every word that needed it reads no label (cap).

### X.15 Deviations and not computed

**Deviations.** None at the plan; anything forced off it takes the conservative option and is logged here.

**Not computed.** Rows at δ = 0.32 and u = 0.6 under the default reading; an unrelaxed J line in a crossing; the pairs I/K and I/J; other δ, offsets, angles and faces; any read after $t_{\mathrm{read}}$; the reachability from a tilted start that leaves an I piece; a bridge whose middle joins the ring; the document's native test, its functional and its 26 percent; the complex frame; synthetic fields of real junctions; any number in physical units; any cell of the scorecard.

## THE PLAN AUDITS AND THEIR FOLDS (2026-11-30)

Four audits, three of the whole plan and one of stage S alone, each in a fresh context with its own code on synthetic fields and no run of any row; each finding was checked with plan-time code before its fold. The drafter and the auditors were instances of one model family, in separate contexts.

*The first audit* found one blocker, ten majors and twelve minors. The blocker: at δ = 0.32 the ring of the relaxed J structure overflows the shrinking ball and its two ends fuse into one port. Its fold restricted ports to the lateral shell, proved the words in the geometry of the rows, applied RES to the bands, rewrote EQ1 as the question of the contracted reading, ran RC at every spacing with the bias stated, gave the piece reader its enclosure rule, and set the drift bound on the largest kinetic energy.

*The second audit*, on what the first fold added, found one blocker, five majors and two minors. The blocker: the lateral ports lose a line that keeps its speed after the contact, so a free pass or an elastic rebound on the scored same-class rows read no label. Its fold took one design change, the typed graph: the crossing read on the K-kind cores, the ring an object of its own, part E's ports back, the read ending when a line nears the ball's surface, the window restored to $t = 19$; it added the fallback spacings at δ = 0.32, the drift bound per row, the smallest pairing tolerance and the bridge plane's normal.

*The third audit*, on the reader of the crossing after the second fold, found two blockers, two majors and five minors, all in the dynamics, and reproduced the typing on all twelve stored ends. Blocker 1: reader (f) read B's class on a circle inside A's band (on the stored J ends at δ = 0.32, invalid for B within 4.75 of A). Blocker 2: the scoring of OW62-E1 hid misses (TETHER and BRIDGE not scored; a K/K bridge, of middle $-1$ or 1, unreadable). The fold split the plan into stage S (frozen) and stage X (not frozen); moved B's class planes outside A's ring by the relaxed ring's own radius (control F, valid on the stored ends with the ring 10 and 20 percent larger); corrected the physics (inside the ring A's core is named K and the K line J, their axes orthogonal: they do not commute, and RECONNECT on a J/K row is a flag; the ring carries no holonomy); restated the scoring with EQ4, departing from the table the author accepted; fixed APPROACHING on a breathing plateau; took the band out of RES (δ = 0.5 back to spacings 0.5 and 0.375); fed the ring read from tracks away from A's core; wrote $t_{\mathrm{read}}$ as the last snapshot read; and marked the bridge inside an intact ring at δ = 0.5 as not settled. One cell was refuted: a K/K reconnection whose corners separate at a quarter of the speed reads RECONNECT in this construction (S1, windows 12.25 and 13.0); and one cell was qualified: the quarter-speed pass of S2 opens at 9.5 when each line keeps a quarter of its own speed, later at a quarter of the closing speed. Stage X was not audited again.

*The audit of stage S* (before its run) found one blocker, four majors and six minors. The blocker: RES, read on each row about the box axis, withheld PIECE LEFT whenever the core moved off the axis (a K core at −0.6 with an I piece at 2.4 reads $r_c$ = 0.0 about the axis). The fold reads RES on the untilted twins and the K lines, whose cores stay on the axis, and gives the result to the rows T of the same δ and spacing (H10 (6), read with RES applied). It also wrote out every construction and reader detail (H9, H10, RC, the grid planes with no interpolation, the weighted centroids, the core cluster chosen by its K-kind nodes, the hole test, the common centroid, the radial step and azimuths of $r_c$); rebuilt H10 (3) on a J line, whose failing input now fails, and set the shifts of H10 (5) so that its failing input fails at every spacing; tightened the gate to $10^{-5}$ (on the stored ends a leftover tilt raises the gate by 0.057 and 0.070 per radian, so $10^{-3}$ would have allowed a symmetry defect of 0.019 and an energy offset of $3 \times 10^{-5}$ of $U$), with LOOSE for a row between the two gates; measured the window of a readable piece (2.0 to 9.0 from the core at δ = 0.32, 2.5 to 9.0 at δ = 0.5) and widened the candidates to 10 from the axis; restated the basis of the tilt (a conjugation that breaks the symmetry and lifts nothing); corrected the statement of the reader's bias, the failing input of H8 (at δ = 0.32), the term $2h$ (dropped), the spacings of the controls (those of the rows) and the status line. One claim was refuted: with core blend 0.6 the reader of $r_c$ reads 16.7 percent low at spacing 0.375 (ratio 0.83) and 7.1 percent at 0.3 (ratio 1.04), as the plan stated, not 7.1 at 0.375. Stage S was frozen after this fold. The fold forced two edits in stage X: X.3 names the center about which its RES is read, and X.6 states its own gate ($10^{-3}$, unchanged) instead of pointing to the tighter gate of stage S.

## FINDINGS OF STAGE S (2026-11-30)

> What the record holds. Every control of S.5 was met: H1, H5, H8, H9, H10 and RC at the first try, H10 (7) at the second, after one defect of the script was fixed; each failing input that the plan names made its control fail, two of them in another way or by a larger margin than the plan states (S.16). All twelve relaxations ended, none at a cap: five CONVERGED, seven LOOSE (the optimizer stopped with the gate between $10^{-5}$ and $1.31 \times 10^{-4}$). **At δ = 0.5 and spacing 0.5 both tilted rows read PIECE LEFT, class I**: in all five planes the K-like core moved 1.36 to 1.40 from the axis and one I piece lay 4.67 to 4.75 from it, the whole reading J, with $U$ 16.8 percent below the twin. At spacing 0.375 the row at ε = 0.1 reads the same, and the row at ε = 0.3 ended LOOSE (gate $2.25 \times 10^{-5}$) and reads no label. **The word at δ = 0.5 is no label** (the two spacings do not agree). At δ = 0.32 RES is met by S.3 ($r_c / h$ of 1.12 to 1.36; both twins ended LOOSE), every tilted row ended LOOSE and reads no label (LOOSE), and **the word at δ = 0.32 is no label**. EX1 and EX2 are contradicted; EX11 is borne out. The findings were corrected after an independent audit and a numbers check (S.16, item 14); no word of a row, a spacing or a δ changed.

All numbers below are read from [`m5_63_s_summary.json`](../data/m5_63_s_summary.json), written by `m5_63_s_report.py` from the end files of the rows, and from the control records of `m5_63_s_reads.py --selftest`. The choices the plan names as its own (the tilt form, its width and two sizes, the gate, the threshold 1 of RES, the words of S.7 and their thresholds) are the plan's, not the author's; so are the readings this stage took where the plan was silent (S.16).

### S.10 The controls

The readers were developed on the constructions of S.5 at δ = 0.4 with every position shifted by 0.13; the first run on the inputs of S.5 was try 1. Every control ran at the spacings of the rows (δ = 0.5: 0.5 and 0.375; δ = 0.32: 0.3 and 0.25) on grids of half-width 12 with a node on the axis, before any row was queued.

| Control | Result | Tries | Deciding Numbers | Failing Input, As Run |
| --- | --- | --- | --- | --- |
| H1, one line | met | 1 | I, J, K around (radius 3) and 1 beside (radius 1.5 at distance 3), valid, at all four spacings; least gap at least 0.319 on the circles around the line and 0.304 on those beside it (J, δ = 0.32, spacing 0.3), largest step 0.27 degrees | the frame without the sign choice: INVALID in 11 of 12 cases (steps 34 to 120 degrees); at δ = 0.32, spacing 0.3, the K line read I, valid (another way, S.16) |
| H5, a melted core | met | 1 | INVALID on the circle of radius 0.3 at all four spacings (least gap 0.150 and 0.129 against 0.25; 0.049 and 0.060 against 0.16) | the gap bound removed: a class returned at all four (J at δ = 0.5, K at 0.32) |
| H8, the pieces | met | 1 | from 1.5 apart, I and K on the circles of radius 0.75 and J around both, at all four spacings; the single J line: one cluster, J on the circle of radius 0.75 | at δ = 0.32, the pair 1.0 apart: the circle of radius 1.5 about the I line reads J, valid, at both spacings |
| H9, a rank exchange | met | 1 | circles of radius 0.5 to 6 in steps of 0.5: at δ = 0.5, K at 0.5 and 1.0, INVALID 1.5 to 3.0, J from 3.5 (branches cross at 2.371); at δ = 0.32, K 0.5 to 2.0, INVALID 2.5 to 3.5, J from 4.0 (cross at 2.777); the same at both spacings | the plain analytic J line: J at every valid radius inside the crossing; radius 0.5 is INVALID (the core melts) at three spacings and reads J at δ = 0.5, spacing 0.5 |
| H10, the static row | met | 1 | (1) SYMMETRIC HELD ($e_{\mathrm{sym}} = 0$ to rounding); (2) PIECE LEFT, I; (3) no label (the tube's cluster reads 1; ASYMMETRIC, NO PIECE); (4) no label at ε = 0.1 and 0.3 ($e_{\mathrm{sym}}$ 0.128 to 0.386); (5) no label; (6) PIECE LEFT, I, RES met on the twin ($r_c$ 0.797 and 0.791 at δ = 0.5; 0.327 and 0.330 at 0.32); at all four spacings. $e_{\mathrm{sym}}$ of the seed at ε = 0.1: 0.0500, 0.0502, 0.0684, 0.0683 | (3) a piece on its offset alone: PIECE LEFT; (5) core nearest the axis, no enclosure test: PIECE LEFT, K; (6) core nearest the axis: PIECE LEFT, K; RES about the box axis at δ = 0.32: $r_c$ 0.0 and 0.056 (spacing 0.3), 0.0 and 0.048 (0.25), UNRESOLVED |
| H10 (7), the window | met | 2 | PIECE LEFT, I for $s$ = 2.5 to 9.0 at δ = 0.5 and 2.0 to 9.0 at 0.32, no label at every other $s$ from 1.0 to 10.5, at all four spacings | the plan names none; none run |
| RC, the core radius | met | 1 | where the closed form is at least $h$: errors of $-7.1$ percent (K, δ = 0.32, spacing 0.3) and $-3.7$ (K, 0.25), at most 1.3 percent on the I lines and on K at δ = 0.5, spacing 0.375; at δ = 0.5, spacing 0.5, the closed form (0.4995) lies below $h$ and is not checked | the radius of the first node along $+y$ whose gap reaches $g_{\ast}$: off by 20 to 93 percent in five of six checked cases (the plan: up to 60) |

Try 1 of H10 (7) was not met at δ = 0.5, $s$ = 9.5, at both spacings: the circle of the whole reached exactly 11.5 (0.5 from the faces) and was read. The rule says "within 0.5"; the comparison had been coded as strict. It was made inclusive, nothing else changed, and every control ran again on the final script (try 2): all met. The largest reach at δ = 0.5, $s$ = 9.5 equals 11.5 bit for bit at both spacings, so the outer edge of the window at δ = 0.5 rests on that equality.

### S.11 The rows and how they ended

L-BFGS-B on `m5_42_eq42.Model` at $J = 0$, half-width 12, $L_1 = 0.03$, $\kappa = v = 1$, the outer shell held at the untilted analytic line, memory 20, no restart. The gate is $\max \lvert \partial U / \partial m \rvert / h^3$ at the optimizer's stop. Every message of the twelve rows was "CONVERGENCE: RELATIVE REDUCTION OF F". The four rows named R at δ = 0.5 are the stored ends of part E, not rerun; their gates were recomputed here and agree with part E's, and their end files carry part E's messages: RELATIVE REDUCTION OF F for R-J50-050, R-J50-0375 and R-K50-0375, ABNORMAL for R-K50-050 (gate $6.4 \times 10^{-8}$, CONVERGED by S.4 whatever the message).

| Row | δ | Spacing (N) | End | Gate | Iterations | $U$ Seed | $U$ End | Energy Per Length | $e_{\mathrm{sym}}$ Seed | $e_{\mathrm{sym}}$ End |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T-J50-050-a | 0.5 | 0.5 (49) | CONVERGED | $6.1 \times 10^{-6}$ | 1473 | 56.4281 | 11.882506 | 0.325856 | 0.0500 | 0.6581 |
| T-J50-050-b | 0.5 | 0.5 (49) | CONVERGED | $3.5 \times 10^{-6}$ | 1429 | 56.5095 | 11.882506 | 0.325856 | 0.1526 | 0.6581 |
| T-J50-0375-a | 0.5 | 0.375 (65) | CONVERGED | $5.0 \times 10^{-6}$ | 2405 | 59.5263 | 11.871579 | 0.326437 | 0.0502 | 0.6570 |
| T-J50-0375-b | 0.5 | 0.375 (65) | LOOSE | $2.25 \times 10^{-5}$ | 2422 | 59.6083 | 11.871579 | 0.326437 | 0.1532 | 0.6570 |
| R-J50-050 (stored) | 0.5 | 0.5 (49) | CONVERGED | $4.8 \times 10^{-6}$ | 509 | | 14.285071 | 0.494315 | | $1.3 \times 10^{-6}$ |
| R-K50-050 (stored) | 0.5 | 0.5 (49) | CONVERGED | $6.4 \times 10^{-8}$ | 311 | | 2.915005 | 0.117154 | | |
| R-J50-0375 (stored) | 0.5 | 0.375 (65) | CONVERGED | $9.5 \times 10^{-6}$ | 701 | | 14.278530 | 0.495362 | | $1.7 \times 10^{-6}$ |
| R-K50-0375 (stored) | 0.5 | 0.375 (65) | CONVERGED | $4.7 \times 10^{-7}$ | 336 | | 2.918294 | 0.117580 | | |
| R-J32-030 | 0.32 | 0.3 (81) | LOOSE | $1.00042 \times 10^{-5}$ | 1061 | 60.9142 | 13.158460 | 0.450840 | $1.7 \times 10^{-15}$ | $2.6 \times 10^{-6}$ |
| R-K32-030 | 0.32 | 0.3 (81) | CONVERGED | $3.6 \times 10^{-6}$ | 492 | 17.2239 | 7.032942 | 0.281373 | | |
| R-J32-025 | 0.32 | 0.25 (97) | LOOSE | $4.4 \times 10^{-5}$ | 1235 | 61.6236 | 13.139330 | 0.451185 | $5 \times 10^{-16}$ | $7.4 \times 10^{-6}$ |
| R-K32-025 | 0.32 | 0.25 (97) | CONVERGED | $4.9 \times 10^{-6}$ | 624 | 17.3808 | 7.030909 | 0.281702 | | |
| T-J32-030-a | 0.32 | 0.3 (81) | LOOSE | $1.82 \times 10^{-5}$ | 2782 | 60.9259 | 12.358177 | 0.392494 | 0.0684 | 0.4299 |
| T-J32-030-b | 0.32 | 0.3 (81) | LOOSE | $1.31 \times 10^{-4}$ | 2672 | 61.0198 | 12.358177 | 0.392494 | 0.2051 | 0.4299 |
| T-J32-025-a | 0.32 | 0.25 (97) | LOOSE | $3.25 \times 10^{-5}$ | 3791 | 61.6354 | 12.338873 | 0.392822 | 0.0683 | 0.4301 |
| T-J32-025-b | 0.32 | 0.25 (97) | LOOSE | $1.45 \times 10^{-5}$ | 3920 | 61.7293 | 12.338873 | 0.392822 | 0.2049 | 0.4301 |

The energy per length is the trapezoid over the planes of the slab $\lvert x \rvert \le 6$, end planes at half weight, over 12. $e_{\mathrm{sym}}$ measures the symmetry of the J line (S.3 (k)) and is left blank for the K lines. No row was cut, capped or relaunched. The two sizes of each tilted pair ended at the same $U$ (to $2 \times 10^{-11}$ at δ = 0.5, to $2.3 \times 10^{-10}$ at 0.32) and the same $e_{\mathrm{sym}}$ to $10^{-6}$. On every tilted row $e_{\mathrm{sym}}$ grew from its seed value (to 13.2 and 13.1 times it at ε = 0.1 and δ = 0.5, 6.3 times at δ = 0.32; 4.3 and 2.1 times at ε = 0.3) and never returned below 0.1 of it.

**The untilted twins also left the symmetric state.** From seeds with $e_{\mathrm{sym}}$ of $1.7 \times 10^{-15}$ (R-J32-030) and $5 \times 10^{-16}$ (R-J32-025), the twins at δ = 0.32 reached 0.084 and 0.102 by iteration 100, above the 0.068 of the seed at ε = 0.1, and then decayed:

| Iteration | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 | 1100 | 1200 | End |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R-J32-030 | 0.0842 | 0.0403 | 0.0187 | 0.00399 | 0.00339 | $8.7 \times 10^{-4}$ | $2.2 \times 10^{-4}$ | $5.3 \times 10^{-5}$ | $1.2 \times 10^{-5}$ | $4.7 \times 10^{-6}$ | | | $2.6 \times 10^{-6}$ (1061) |
| R-J32-025 | 0.102 | 0.0477 | 0.0317 | 0.0156 | 0.00444 | 0.00303 | 0.00133 | $3.8 \times 10^{-4}$ | $1.3 \times 10^{-4}$ | $4.7 \times 10^{-5}$ | $1.9 \times 10^{-5}$ | $9.2 \times 10^{-6}$ | $7.4 \times 10^{-6}$ (1235) |

The optimizer steps along the gradient in the six stored components, in which each off-diagonal entry counts once while it enters the matrix twice. On the untilted seed the gradient of $U$ taken as a matrix keeps the J symmetry (defect $2.1 \times 10^{-15}$ at δ = 0.32, spacing 0.3; $1.4 \times 10^{-15}$ at δ = 0.5, spacing 0.5), while the six-component gradient does not (defect 0.118 and 0.188, against its largest entry 0.167 and 0.326; `step_symmetry_on_the_seed` in the summary, a read-only print on the seeds). So every relaxation of this stage, the twins included, is pushed off the symmetric state by the optimizer itself, and the seeded tilt is not the only thing that breaks the symmetry. Each twin is a symmetric end that recovered from a perturbation of order 0.1, not a relaxation protected by the symmetry. The stored twins at δ = 0.5 carry no history of the defect.

![e_sym against the iteration, over its value on the row's seed, for the eight tilted rows (dashed: the threshold of SYMMETRIC HELD)](../plots/m5_63_s_esym.png)

The cross-sections of every row in the five planes of reader (k), with the start (the seed at ε = 0.3, whose least gap equals the untilted line's, since the tilt is a conjugation) and the symmetry defect per node in the plane $x = 0$:

![delta = 0.5, spacing 0.5: the least gap in the five planes of the seed and of the four ends, and the symmetry defect per node](../plots/m5_63_s_cross_50_050.png)

![delta = 0.5, spacing 0.375: the same](../plots/m5_63_s_cross_50_0375.png)

![delta = 0.32, spacing 0.3: the same](../plots/m5_63_s_cross_32_030.png)

![delta = 0.32, spacing 0.25: the same](../plots/m5_63_s_cross_32_025.png)

### S.12 RES, the core radius and the band

Reader (l) in the plane $x = 0$ about the box axis. RES asks $r_c \ge h$ on the twin and on the K line (S.3); their ends are stated beside it (S.16, item 11).

| δ | Spacing | Twin: $r_c$ ($r_c / h$), End | K Line: $r_c$ ($r_c / h$), End | Twin's Band, $R_{\mathrm{in}}$ To $R_{\mathrm{out}}$ (Width Over $2h$) | RES |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 0.5 | 0.7205 (1.44), CONVERGED | 0.7945 (1.59), CONVERGED | 2.621 to 3.785 (1.16) | met |
| 0.5 | 0.375 | 0.7183 (1.92), CONVERGED | 0.7873 (2.10), CONVERGED | 2.622 to 3.780 (1.54) | met |
| 0.32 | 0.3 | 0.3366 (1.12), LOOSE | 0.3383 (1.13), CONVERGED | 3.858 to 5.278 (2.37) | met; the twin ended LOOSE, above the gate by $4.2 \times 10^{-10}$ |
| 0.32 | 0.25 | 0.3379 (1.35), LOOSE | 0.3396 (1.36), CONVERGED | 3.857 to 5.275 (2.83) | met; the twin ended LOOSE |

The K lines have no band. The $r_c$ of each row T about its core cluster's centroid in the plane $x = 0$: 0.7720 (T-J50-050, both sizes), 0.7678 (T-J50-0375, both), 0.3349 (T-J32-030, both), 0.3353 (T-J32-025, both); about the box axis the same rows read 0.0 (δ = 0.5) and 0.325, 0.326 (δ = 0.32).

![The azimuthal mean of the least gap against the radius about the box axis, plane x = 0, for the twins and the K lines (g* solid, r = h dotted)](../plots/m5_63_s_gap_profiles.png)

### S.13 The words

**The rows T**, by the rule of S.7 (read by (k) at the end of a CONVERGED row where RES is met). Values in parentheses are prints from ends that give no word.

| Row | End | RES | Pieces Per Plane | Piece Class | Whole | $e_{\mathrm{sym}}$ End Over Seed | Word |
| --- | --- | --- | --- | --- | --- | --- | --- |
| T-J50-050-a | CONVERGED | met | 1, 1, 1, 1, 1 | I in all | J, valid, in all | 13.16 | PIECE LEFT, I |
| T-J50-050-b | CONVERGED | met | 1, 1, 1, 1, 1 | I in all | J, valid, in all | 4.31 | PIECE LEFT, I |
| T-J50-0375-a | CONVERGED | met | 1, 1, 1, 1, 1 | I in all | J, valid, in all | 13.08 | PIECE LEFT, I |
| T-J50-0375-b | LOOSE | met | (1, 1, 1, 1, 1) | (I) | (J) | 4.29 | no label (LOOSE) |
| T-J32-030-a | LOOSE | met | (1, 1, 1, 1, 1) | (I) | (J) | 6.28 | no label (LOOSE) |
| T-J32-030-b | LOOSE | met | (1, 1, 1, 1, 1) | (I) | (J) | 2.10 | no label (LOOSE) |
| T-J32-025-a | LOOSE | met | (1, 1, 1, 1, 1) | (I) | (J) | 6.29 | no label (LOOSE) |
| T-J32-025-b | LOOSE | met | (1, 1, 1, 1, 1) | (I) | (J) | 2.10 | no label (LOOSE) |

| δ | Spacing | Word At The Spacing | Rule |
| --- | --- | --- | --- |
| 0.5 | 0.5 | PIECE LEFT, I | both sizes PIECE LEFT with the same class |
| 0.5 | 0.375 | no label | the size ε = 0.3 reads no label (LOOSE); S.7 names "otherwise" TILT-DEPENDENT (S.16, item 13) |
| 0.32 | 0.3 | no label | both sizes read no label (LOOSE) |
| 0.32 | 0.25 | no label | both sizes read no label (LOOSE) |

**The word at δ = 0.5: no label** (the spacings read PIECE LEFT, I and no label; the word stands only if they agree). **The word at δ = 0.32: no label** (both spacings read no label). Beside each, unscored, as part E's amendment ruled (E.16): "A split of J is expected" (the author, 2026-11-29); it names no row, time or separation.

**Beside it, for stage X** (S.7: at each δ and spacing, whether both tilted ends lie below the twin by more than $10^{-6}$ of the twin's $U$; only CONVERGED rows enter the comparison, so a spacing with a row that is not CONVERGED is not read). Values in parentheses involve a row that is not CONVERGED and are prints only.

| δ | Spacing | $(U_T - U_R) / U_R$, ε = 0.1 And 0.3 | Per Length, ε = 0.1 And 0.3 | Read |
| --- | --- | --- | --- | --- |
| 0.5 | 0.5 | $-0.16819$, $-0.16819$ | $-0.34079$, $-0.34079$ | YES |
| 0.5 | 0.375 | ($-0.16857$), ($-0.16857$) | ($-0.34101$), ($-0.34101$) | not read (LOOSE: the row at ε = 0.3) |
| 0.32 | 0.3 | ($-0.06082$), ($-0.06082$) | ($-0.12942$), ($-0.12942$) | not read (LOOSE: both tilted rows and the twin) |
| 0.32 | 0.25 | ($-0.06092$), ($-0.06092$) | ($-0.12935$), ($-0.12936$) | not read (LOOSE: both tilted rows and the twin) |

The outcome for X.5 is the same whether these spacings read NO or not read: neither δ reads PIECE LEFT.

### S.14 The prints

**Per plane, reader (k).** On every tilted end the five planes read alike; the ranges below run over the planes.

| Rows | Core Cluster: Distance From Axis (K-Kind Nodes) | CORE MOVED | Candidates: Distance From Core, Class, Enclosed (Nodes) | Ring |
| --- | --- | --- | --- | --- |
| T-J50-050-a, -b | 1.359 to 1.401, along $+y$ (7) | yes, every plane | one: 4.67 to 4.75, I, no (14, I kind); centroid at $y = -3.31$ to $-3.35$ | none |
| T-J50-0375-a, -b | 1.395 to 1.432, along $+y$ (12 to 14) | yes, every plane | one: 4.69 to 4.76, I, no (21); $y = -3.30$ to $-3.33$ | none |
| T-J32-030-a, -b | 0.104 to 0.108 (4) | no | one: 5.64 to 5.72, I, no (36 to 38); $y = -5.53$ to $-5.61$ | none |
| T-J32-025-a, -b | 0.112 to 0.115 (6) | no | one: 5.65 to 5.72, I, no (51 to 56); $y = -5.54$ to $-5.60$ | none |
| twins R-J (all four) | 0.000 (5 to 9) | no | the ring: 0.00 from the core, NOT READ, enclosed (88 to 640, I kind) | one |
| K lines (all four) | 0.000 (5 to 13) | no | none | none |

Every piece of the tilted ends lies inside the window of S.3 (k), with no ring to clear; the whole reads J, valid, on circles of radius 4.07 (T-J50-050), 4.20 (T-J50-0375), 4.60 to 4.63 (T-J32-030) and 4.57 to 4.76 (T-J32-025).

**Print (j)** on the planes nearest $\pm 2$ (the two planes read alike on every row). Coordinates are $(y, z)$. Classes only: the sign of the element is not an invariant (it follows the column signs of the eigensolver and can differ between the two planes on one cluster); the class is the content.

| Rows | Clusters (Nodes, K Kind) | Holonomy Of Each |
| --- | --- | --- |
| T-J50-050-a, -b | at $(-3.31, 0)$ (14, 0); at $(1.36, 0)$ (7, 7) | I on radius 1.5; K on radius 1.0 |
| T-J50-0375-a, -b | at $(-3.30, 0)$ (21, 0); at $(1.39, 0)$ (14, 14) | I on radius 1.5; K on radius 1.0 |
| T-J32-030-a, -b | at $(-5.53, 0)$ (38, 0); at $(0.10, 0)$ (4, 4) | I on radius 1.5; K on radius 0.75 |
| T-J32-025-a, -b | at $(-5.54, 0)$ (51, 0); at $(0.11, 0)$ (6, 6) | I on radius 1.5; K on radius 0.75 |
| R-J50-050, R-J50-0375 | the ring at the axis (88 and 172, 0); the core at the axis (5 and 9, all K kind) | ring NOT RESOLVED; core K on radius 0.75 |
| R-J32-030, R-J32-025 | the ring (456 and 624, 0); the core (5, 5) | ring NOT RESOLVED; core K on radius 0.75 |
| the K lines | one cluster at the axis | K on radius 1.0 (δ = 0.5) and 0.75 (δ = 0.32) |

**Energies.** The tilted ends lie 16.8 percent (δ = 0.5) and 6.1 percent (δ = 0.32) of $U$ below their twins, and 34.1 and 12.9 percent below them per unit length. The figures at δ = 0.32 compare LOOSE ends with a LOOSE twin, and at δ = 0.5, spacing 0.375, one LOOSE end: they are prints and decide nothing. On the seeds of δ = 0.32 the tilt raised $U$ by 0.0117 (ε = 0.1) and 0.1056 (ε = 0.3) at spacing 0.3, and by 0.0117 and 0.1057 at 0.25.

### S.15 The expectations

Stage S carries no registered prediction of the author with a number or a probability (§ 1); "A split of J is expected" is quoted beside the words of S.13, unscored. The registered expectations of the drafter, by the letter of the rows:

| # | Expectation | Confidence | Outcome | Score |
| --- | --- | --- | --- | --- |
| EX1 | the word at δ = 0.32 is PIECE LEFT | 40 percent | no label | contradicted |
| EX2 | the word at δ = 0.5 is SYMMETRIC HELD | 45 percent | no label (one spacing PIECE LEFT, I) | contradicted |
| EX11 | RES is met at spacing 0.3 at δ = 0.32 (on R-J32-030 and R-K32-030) | 55 percent | met by S.3: $r_c / h$ of 1.12 (R-J32-030, which ended LOOSE) and 1.13 (R-K32-030) | borne out |

### S.16 Deviations

1. The window and the ring clearance of S.3 (k) were read as properties of the reader, measured by H10 (7), not as extra filters of the word: the failing input of H10 (5) needs a reader without such a filter to read PIECE LEFT, K with a piece 1.0 to 1.5 from the core, and that failing reader changes only the core choice and the enclosure test. Each piece's window and ring clearance are printed (every piece of the tilted ends lies inside the window, with no ring). This was decided on the development inputs, before any control input was read.
2. Two reasons for "no label" that S.7 does not name are coded where they would apply: PIECE CLASSES DIFFER and UNCLASSIFIED. Neither occurred.
3. S.3 (k) does not say how a tie in the count of K-kind nodes is broken; the reader takes the tied cluster nearest the axis and prints the tie. No tie occurred.
4. The inputs of H10 other than (6) were read with RES taken as met; only (6) says "read with RES applied".
5. H1: the failing input failed in every case, and in one case in another way than the plan states: at δ = 0.32, spacing 0.3, the K line read without the sign choice returned I, valid, not INVALID.
6. RC: the failing input was off by up to 93 percent (the K line at δ = 0.32, spacing 0.3: 0.6 against 0.311), more than the plan's "up to 60 percent"; one checked case (I, δ = 0.32, spacing 0.25: 0.5 against 0.4995) did not fail.
7. The plan names no failing input for H10 (7); none was run, so that control was not shown able to fail.
8. H10 (7) was not met at try 1: "within 0.5 of the box's faces" had been coded as strict, and at δ = 0.5, $s$ = 9.5, the whole's circle lay exactly 0.5 from the faces. The comparison was made inclusive (no threshold or input changed) and all controls ran again; try 2 met them all.
9. The reads in a plane repeat the grid plane along $x$, so that no value is interpolated between planes (S.3, the planes); the class reader of part E is used unchanged.
10. S.8 says the stage uses at most four slots. All twelve rows were queued after the controls, and the shared launcher lent idle slots to the stage: up to eight of its rows ran at once, inside the shared ceiling of twelve. No computation depends on the slot count.
11. RES with a twin that ended LOOSE. A stricter reading was first applied: that a read on a row not CONVERGED does not decide RES. It was coded in the first version of `m5_63_s_report.py`, written before R-J32-030 ended; it was first applied, and logged as a deviation, after R-J32-030 had ended LOOSE and been read, and the report script was edited again after that end (the reason at a spacing, the plot limits). It gave RES not met at δ = 0.32, UNRESOLVED among the reasons of the four rows T there, and EX11 contradicted. S.3 says RES "is met if $r_c \ge h$ on both", and S.4 bars a row that is not CONVERGED from a word and from the energy comparison only; after the audit the letter was applied: RES is met at both spacings of δ = 0.32, with the LOOSE ends of the twins stated beside it (R-J32-030 above the gate by $4.2 \times 10^{-10}$), the rows T there read no label (LOOSE), and EX11 is borne out. No word of a row, a spacing or a δ changes by this.
12. No row was rerun: the seven LOOSE ends are stops of the optimizer's own test, not faults of the code.
13. The reason given at a spacing: S.7 gives "no label (TILT-DEPENDENT)" for every case other than the two words; where a size reads no label for its own end word, the record states that reason (LOOSE) and names TILT-DEPENDENT beside it at δ = 0.5, spacing 0.375. A reading; no word depends on it.
14. 2026-11-30: the findings were corrected after an independent audit and a numbers check of 2026-11-30, in the lead blockquote, S.10 (H1, H9, H10 (7)), S.11 (the stored messages, the twins' history of the symmetry defect and the step of the optimizer), S.12, S.13 (the rows T at δ = 0.32, the reason at a spacing, the read for stage X), S.14 (print (j) by class, the energies), S.15 (EX11), S.16 (items 11, 13, 14) and S.17; the summary JSON was regenerated (RES by S.3, the read for stage X, the print `step_symmetry_on_the_seed`).

### S.17 What this does not show

The limits of S.1 stand. The action is that of S.2 with toy parameters on half-width 12 with the faces held, so a word holds on this lattice action and not in a continuum limit. The faces are held at the untilted analytic line, so a piece that leaves is a bowed piece between held ends, read here in five planes within $\lvert x \rvert \le 2$. One tilt form at two sizes was run, and the seeded tilt is not the only thing that breaks the symmetry: the optimizer's step in the six stored components does too, so the untilted twins left the symmetric state (defect up to 0.084 and 0.102) and returned to it (S.11); the twin is a symmetric end that recovered from a perturbation of order 0.1, not a relaxation protected by the symmetry. A relaxation by L-BFGS-B ends at a gradient gate, and seven of the twelve ends stopped above it, by the optimizer's relative-reduction test: those ends give no word, and what is printed of them is not a word. The one word given at a spacing, PIECE LEFT, I at δ = 0.5 and spacing 0.5, rests on two sizes that reached the same end ($U$ equal to $2 \times 10^{-11}$): the two seeds relaxed to one state, which does not show that this state is the only one a tilt reaches. A piece is read only inside the window of S.3 (k). The run reads no dynamics, no crossing and no free line. Not computed: tilts of other forms or sizes; faces other than held; δ other than 0.32 and 0.5; a piece outside the window of (k); any dynamics.

### S.18 Equation-to-code map (new code)

| Term | Function | File |
| --- | --- | --- |
| The static action $U$ and its gradient | `Model.evaluate`, `kernel` (unchanged) | [`m5_42_eq42.py`](../scripts/m5_42_eq42.py) |
| The analytic line of class $a$ with core blend $r_s$ | `line_x` (on part E's `line_M`) | [`m5_63_s_seeds.py`](../scripts/m5_63_s_seeds.py) |
| Two lines with disjoint supports, one blend each | `two_lines_x`, `k_and_i` | [`m5_63_s_seeds.py`](../scripts/m5_63_s_seeds.py) |
| The tilted seed $M_T = R_t M_R R_t^{\mathsf T}$, $R_t = e^{\varepsilon b G_1}$, the held shell | `tilt_angle`, `tilted_M`, `row_seed` | [`m5_63_s_seeds.py`](../scripts/m5_63_s_seeds.py) |
| The fields of H9 and of H10 (3), (4), (5) | `h9_M`, `h9_crossing_radius`, `tube_M`, `h9_turned_M` | [`m5_63_s_seeds.py`](../scripts/m5_63_s_seeds.py) |
| The relaxation, the gate, the end words | `run_row`, `end_word` | [`m5_63_s_run.py`](../scripts/m5_63_s_run.py) |
| The energy per length (trapezoid over $\lvert x \rvert \le 6$) | `energy_line` (density by part E's `udens`) | [`m5_63_s_run.py`](../scripts/m5_63_s_run.py) |
| The class reader (a) | `holonomy` (unchanged), called by `hol_plane` | [`m5_62_e_reads.py`](../scripts/m5_62_e_reads.py), [`m5_63_s_reads.py`](../scripts/m5_63_s_reads.py) |
| Core nodes, K kind, clusters, weighted centroids | `node_gaps`, `clusters` | [`m5_63_s_reads.py`](../scripts/m5_63_s_reads.py) |
| Print (j) | `reader_j` | [`m5_63_s_reads.py`](../scripts/m5_63_s_reads.py) |
| Reader (k): the core cluster, candidates, pieces, the whole | `reader_k`, `read_planes` | [`m5_63_s_reads.py`](../scripts/m5_63_s_reads.py) |
| $e_{\mathrm{sym}} = \max_n \lVert F M(R x_n) F^{\mathsf T} - M(x_n) \rVert_F$ | `esym`, `frame_F` | [`m5_63_s_reads.py`](../scripts/m5_63_s_reads.py) |
| Reader (l), $r_c$, the band, RES | `gap_profile`, `reader_l`, `res_met` | [`m5_63_s_reads.py`](../scripts/m5_63_s_reads.py) |
| The words of S.7 | `word_T` (a row), `combine` and `main` (a spacing, a δ, the read for stage X) | [`m5_63_s_reads.py`](../scripts/m5_63_s_reads.py), [`m5_63_s_report.py`](../scripts/m5_63_s_report.py) |
| The controls of S.5 | `c_h1`, `c_h5`, `c_h8`, `c_h9`, `c_h10`, `c_h10w`, `c_rc` | [`m5_63_s_reads.py`](../scripts/m5_63_s_reads.py) |

### S.19 The local arrays and their regeneration

The end fields and checkpoints stay local under `checkpoints/m5_63/s/` (not tracked); the stored ends of part E at δ = 0.5 are those of [M5.62](m5_62_task_details.md), E.24. Every command runs from the repository root with `R = openwave/xperiments/m5_liquid_crystal/research`, one thread per process.

| Array | Command |
| --- | --- |
| `checkpoints/m5_63/s/rows/<row>/end.npz` (the end field and its axis) and `<row>.end.json`, for each of the twelve rows of S.6 | `python -I R/scripts/m5_63_s_run.py --row <row> --deadline <epoch>` |
| the control record `checkpoints/m5_63/s/controls/selftest_try2.json` | `python -I R/scripts/m5_63_s_reads.py --selftest --out <file>` |
| the reads `checkpoints/m5_63/s/reads/<row>.json`, the summary and the plots | `python -I R/scripts/m5_63_s_report.py` (it reuses the reads already written) |

## THE AUTHOR'S ANSWER ON THE GAPS (2026-12-01)

The note of 2026-11-30 named the open point of stage X: at δ = 0.5 the two gaps are equal, against the unequal gaps of the ask. The author answered on 2026-12-01 at 05:35 UTC ([discussioncomment-20044536](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20044536); [thread record](m5_32_convo.md)): "For unequal gaps with resolved cores, δ = 0.4 is a compromise (gaps 0.6 and 0.4). Alternatively keep δ = 0.32 and halve the spacing only near the crossing. Either is fine with us if the plan states the core radius in spacings."

**The choice, made on 2026-12-01: δ = 0.4.** Stage X is not frozen, and nothing of it ran. Its next draft takes δ = 0.4 for the crossing: a row family at δ = 0.4 needs its own static rows first (the relaxed single lines, the tilted J line and its twin, by the rules of stage S), since no state of this task was relaxed to an end at that δ; the engine works on one uniform grid, so a spacing halved only near the crossing would be new code with its own controls. The findings of stage S above stand as written, at δ = 0.5 and 0.32.

**A fourth audit of stage X, on record here.** After the plan was split into two stages, a fourth audit read stage X alone on 2026-11-30, in a fresh context with its own code on synthetic fields and no run of any row. It found two blockers and five majors, and none was folded. Blocker 1: on a pair of K lines, a reconnection whose corners still touch reads BRIDGE. Blocker 2: TETHER on a row of a J structure and a K line can be read only at small separations, since the plane of the read falls inside the band of the J structure. The majors: the critical path of the rows against the cap, with a fallback that cannot finish inside it; the default of EQ4, which departs from the table the author accepted; the ring object taking in the middle of a bridge on a row of a J structure and a K line; the bound of one control of the stepper, which has no basis; and the default of EQ2, which starts from a state the reachability checks never covered. Stage X stays not frozen.

**What the next draft takes from it and from the choice of δ.** EQ4 is withdrawn: OW62-E1 keeps the scoring table the author accepted on 2026-11-29, with the stricter reading printed beside it. EQ3 changes with δ: the same-class pair is scored at δ = 0.4, where the gaps are unequal, with the equal-gap pair at δ = 0.5 (the control of the author's answer of 2026-11-29) printed beside. The crossing rows at δ = 0.32 are not in the default list of the next draft.

## STAGE S AT δ = 0.4 (addition of 2026-12-01; frozen before its rows)

This addition runs the static rows of stage S at δ = 0.4, the value chosen on 2026-12-01 for the crossing (the section above). The rules of S.2 to S.9 are carried by reference: the action and the core threshold of S.2 ($g_{\ast} = \tfrac12 \min(\delta, 1 - \delta)$ = 0.2 at δ = 0.4), the readers (a), (j), (k), (l) of S.3, the seed and the gate of S.4, the controls of S.5, the words and prints of S.7, the machine rules of S.8. **What this addition changes**, each with its reason where it is written: S.4's end rule (a continuation of restarts after a stop above the gate, every stop given a word, a flag on a restart that moves the reads: S40.3); S.3's RES (read only on ends that are CONVERGED or LOOSE, not read when a core sits off the axis, and taken from a twin that passes a test of symmetry, with the symmetric-step twin as its fallback: S40.2, S40.4); the expected failing ways of H1 and RC and the new known answers of S.5 at δ = 0.4 (S40.5); S.8's slots (S40.9). A builder who has S.1 to S.9 and this section has no choice left to make. The findings S.10 to S.19 stay as written; the reads of this addition go in a new section.

### S40.1 Scope, history, limits, done

**Scope.** The families of S.6 at δ = 0.4, half-width 12, spacings 0.3 and 0.25: the tilted J line at ε = 0.1 and 0.3, its untilted twin, the K line; the twin relaxed with a step that keeps its symmetry (S40.4); and the relaxed I line, which the dated section above names among "the relaxed single lines" and stage X reads. Every row ends under S40.3. A separate, optional part (S40.10) continues the seven LOOSE rows of stage S under the same rule.

**History at δ = 0.4 (what existed before this section).** No state was relaxed to an end at δ = 0.4. Three things touched δ = 0.4 before this section. (1) The readers of stage S were developed on the constructions of S.5 at δ = 0.4 with every position shifted by 0.13, at the spacings 0.5, 0.375, 0.3 and 0.25, with the blends of δ = 0.32 and 0.5 (S.10). (2) The smoke test of `m5_63_s_run.py` relaxed the tilted J seed at δ = 0.4, ε = 0.3, on half-width 6 ($N$ = 25, spacing 0.5) for 60 iterations. Its end file, state and log (with $U$ and $e_{\mathrm{sym}}$) exist in the local run folder of stage S; they were not read for this addition. They could have told how $U$ and the symmetry defect of a tilted seed at δ = 0.4 move over its first 60 iterations on a smaller box and a coarser grid, far from any end; they hold no read of (k) or (l). (3) The plan-time probes of this section built the constructions of S40.5 and S40.6 at δ = 0.4 and evaluated $U$ and its gradient once on the untilted J seed at both spacings (S40.4), with no descent; they read no stored end. What (1) takes from the controls is stated in S40.5.

**Limits.** The limits of S.1 and S.17 hold: the action with toy parameters on half-width 12, faces held at the untilted analytic line, one tilt form at two sizes, a piece read only inside the window of (k). In addition: (1) the expected core radii of S40.2 are interpolations of the record at δ = 0.32 and 0.5, not a relaxation at δ = 0.4; (2) the continuation of S40.3 changes how an optimizer stop is followed, not the gate; (3) the symmetric-step twin shows the relaxed symmetric state, not its stability (S40.4); (4) no third spacing is staged (S40.2).

**Definition of done.** Every control of S40.5 met or recorded as not met with its cost applied; every row of S40.2 with its end word, its segments, restarts and flags; the reference twin and RES at both spacings; every row T with one word of S.7 or "no label" with its reason; the word at δ = 0.4; the prints of S.7 and of S40.4; the read for stage X (S40.7); the findings embed the cross-sections of every row in the planes of (k); a numbers check on a different model and an adversarial audit in a fresh context with a neutral brief; `check-docs --changed` clean. The optional part, if its go is given, has its own done: every continued row with its end word and the reads of S40.10 in their own section.

**Gating.** (1) An audit of this addition in a fresh context, folded; (2) the user's go, which names whether the optional part of S40.10 is included. The controls of S40.5 run before any row. No question goes to the author before the run: their condition, "if the plan states the core radius in spacings", is met by S40.2.

### S40.2 The rows, the spacings and the core radius in spacings

**The closed form RC is held to.** For the analytic line of S.2 with core blend $r_s$, the two turned eigenvalues are $m \pm \tfrac12 w \Delta$, and the least gap near the core is $w \Delta$ until it reaches $g_{\ast}$:

```math
r_c = r_s \sqrt{ - \ln \big( 1 - g_{\ast} / \Delta \big) } , \qquad \Delta = 1 - \delta \ \ (\mathrm{K \ line}) , \qquad \Delta = \delta \ \ (\mathrm{I \ line})
```

At δ = 0.4 and $r_s$ = 0.6 (the seeds' blend), $r_c$ = 0.382 for K and 0.4995 for I (`closed_rc` of `m5_63_s_reads.py`, plan time); the analytic J seed's least gap reaches $g_{\ast}$ at 0.574. This is a reference, not a bound: the relaxed state does not remember the seed's blend.

**What the record supports.** Every relaxed line on record is wider than the closed form of the seed's blend: the K lines 1.09 times it at δ = 0.32 and 1.58 at 0.5, the twins' K-like cores 1.08 and 1.44, the I lines 2.04 to 2.11 (S.5, H10; S.12). The smallest relaxed K-like core on record is 0.337 (the twin at δ = 0.32, where the closed form is smaller, 0.311), already above $h$ = 0.3; relaxed K-like radii grew with δ from 0.337 to 0.72 to 0.79. Two interpolations in δ between the record's (the plan's, not measurements): of the factor over the closed form (K 0.50, the twin's core 0.475), and of the radius itself (K 0.54, the twin's core 0.51).

**The core radius in spacings (the author's condition).** RES asks $r_c \ge h$ (S.3), a core diameter of at least two spacings.

| Line | Spacing ($N$) | Closed Form Of The Seed's Blend: $r_c$, In Spacings | As Read By (l) (RC, Plan Time) | Two Interpolations: $r_c$, In Spacings | Core Diameter In Spacings |
| --- | --- | --- | --- | --- | --- |
| K line | 0.3 (81) | 0.382, 1.27 | 0.374, 1.25 ($-2.2$ percent) | 0.50 and 0.54: 1.67, 1.80 | 2.5 to 3.6 |
| K line | 0.25 (97) | 0.382, 1.53 | 0.3745, 1.50 ($-2.0$ percent) | 0.50 and 0.54: 2.00, 2.16 | 3.1 to 4.3 |
| Twin (its K-like core) | 0.3 | 0.382, 1.27 | as the K line | 0.475 and 0.51: 1.58, 1.69 | 2.5 to 3.4 |
| Twin (its K-like core) | 0.25 | 0.382, 1.53 | as the K line | 0.475 and 0.51: 1.90, 2.03 | 3.1 to 4.1 |
| Tilted J (its core cluster, a print) | 0.3, 0.25 | | | as the twin | |
| I line | 0.3, 0.25 | 0.4995: 1.67, 2.00 | 0.502, 0.499 | about 1.04 (the record's 1.05 and 1.02): 3.5, 4.2 | 6.9 to 8.3 |

**The choice: spacings 0.3 and 0.25.** If the relaxed core at δ = 0.4 is no narrower than the closed form of the seed's blend, as every relaxed line on record was, RES is met with a margin of 25 percent at 0.3 and 50 percent at 0.25 (read with the reader's bias); if it is no narrower than the smallest K-like core on record, 0.337, with 12 and 35 percent; at the two interpolations, 58 to 116 percent. Spacing 0.375 is not taken: the closed form reads 0.359 there, 0.96 of $h$. The two spacings are those of δ = 0.32 in stage S, so the rows are of the class of record of its rows at δ = 0.32. The threshold 1 of RES is stage S's (S.3), unchanged; the spacings, the interpolations and the margins are the plan's.

**No fallback spacing.** The word at δ = 0.4 stands only if both spacings give it (S.7), so RES not met (or not read) at one spacing loses the word at δ = 0.4. No third spacing is staged: the margins above make it unlikely, a spacing of 0.2 ($N$ = 121) would be a row class with no record in this task, and a fallback is a choice made after a read. If it happens, the reads of the other spacing are printed without a word, and a later dated amendment may stage a third spacing before any of its rows run.

**The rows** (half-width 12, $N = 2H/h + 1$, the axis through a node; seeds and faces as S.4, the I and K lines untilted with $r_s$ = 0.6; every row ends by S40.3).

| Row | Line | Spacing ($N$) | Seed | Step | Role |
| --- | --- | --- | --- | --- | --- |
| R-K40-030, R-K40-025 | K | 0.3 (81), 0.25 (97) | untilted | six components (stage S) | RES |
| R-J40-030, R-J40-025 | J | 0.3, 0.25 | untilted | six components (stage S) | the twins: the reference of RES and of the energy read, if they pass the test below |
| R-J40-030-S, R-J40-025-S | J | 0.3, 0.25 | untilted | isometric (S40.4) | the fallback reference; printed beside otherwise |
| T-J40-030-a, -b | J | 0.3 | tilt 0.1, 0.3 | six components (stage S) | the words |
| T-J40-025-a, -b | J | 0.25 | tilt 0.1, 0.3 | six components (stage S) | the words |
| R-I40-030, R-I40-025 | I | 0.3, 0.25 | untilted | six components (stage S) | printed: $U$, $r_c$, end word, for stage X; decide nothing |

Twelve relaxations. On the seeds at δ = 0.4 (plan time), $e_{\mathrm{sym}}$ is 0.0603 at ε = 0.1 and 0.182 at ε = 0.3 at both spacings, so SYMMETRIC HELD asks at most 0.0060 and 0.018 at the end (S.7's factor 0.1, unchanged).

**The reference twin (added; declared before the run).** At each spacing, R-J40 is the reference twin if its end is CONVERGED or LOOSE, it carries no flag RESTART MOVED (S40.3), reader (k) finds zero pieces in every one of the five planes, and its $e_{\mathrm{sym}}$ is at most 0.0060 (one tenth of the seed's at ε = 0.1: 0.00603 at both spacings). If it fails, R-J40-S of that spacing is the reference if it passes the same test. If neither passes, RES and the read for stage X at that spacing are not read (TWIN NOT SYMMETRIC), and the rows T there read no label for that reason. Reason: CORE OFF AXIS alone (below) would let pass a twin that the six-component step pushed into the asymmetric state: at δ = 0.32 the tilted ends keep their core 0.104 to 0.115 from the axis (S.14); at plan time, a K core 0.1 off the axis with an I piece 5.7 from it reads its core 0.09 and 0.10 from the axis, RES about the axis met ($r_c$ 0.525 and 0.530), while the test reads one piece per plane and $e_{\mathrm{sym}}$ 1.17: not a reference. The test's bars are those of S.7 (no piece; a tenth of the seed's defect), applied to the twin; the rule is the plan's. A reference taken from R-J40-S is reported as such: its step differs from the rows T's.

**RES at δ = 0.4.** At each spacing, RES is read by (l) about the box axis on the reference twin and on R-K40, met if $r_c \ge h$ on both. It is read only on ends that are CONVERGED or LOOSE (their end words printed beside, as S.16, item 11, settled); any other end, a cut row or a K line with the flag RESTART MOVED gives "RES not read" at that spacing, and the rows T there read no label (UNRESOLVED, with the reason). **CORE OFF AXIS (added).** If the core cluster of (k) in the plane $x = 0$ of the reference twin or of R-K40 lies more than 0.5 from the box axis, RES is not read (UNRESOLVED: CORE OFF AXIS). Reason: S.3 reads RES about the axis because the untilted cores stay there "by the symmetry of the seed and the lattice", but the optimizer's step does not keep that symmetry (S.11); a core off the axis would read $r_c$ near 0 about it and withhold for the wrong reason. The 0.5 is the bar of CORE MOVED (S.7); the rule is the plan's.

### S40.3 The end rule: the continuation

**What stage S showed.** Seven of the twelve ends of stage S stopped by the optimizer's relative-reduction test with the gate between $10^{-5}$ and $1.31 \times 10^{-4}$, and gave no word (S.11, S.16 item 12). With `ftol` $10^{-15}$ that test stops when one iteration lowers $U$ by less than $10^{-15}$ of $U$: a stop of the optimizer's own test, not a gradient small enough for the reads that S.4's gate serves.

**The rule (declared before the run; the gate stays).**

| Step | Rule |
| --- | --- |
| Segment 1 | the optimizer of stage S unchanged: L-BFGS-B over the free nodes on `m5_42_eq42.Model` at $J = 0$, memory 20, `ftol` $10^{-15}$, `gtol` 0, from the seed. Its end word by S.4 is printed (comparable with stage S) |
| A stop | any end of a segment other than the iteration cap and a cut: the relative-reduction test, an abnormal line search, the evaluation limit, or any other message |
| At a stop | the gate is read: at most $10^{-5}$, the row ends CONVERGED; above it, a restart, while restarts remain |
| From what | the last iterate of the stopped segment, bit for bit (its saved field), with a fresh memory |
| How often | at most three restarts; a restart that makes no iteration ends the continuation (the addition's own rule: a restart that cannot move ends the loop) |
| Settings of a restart | L-BFGS-B, memory 20, `ftol` 0, `gtol` $10^{-6} h^3$ (a tenth of the gate, on the gradient the gate reads) |
| The iteration cap | 10000 iterations in total over the segments, as S.4; a resume after a process stop continues the same segment and is logged, not counted as a restart |
| CAPPED | the cap reached. It wins over CONVERGED, as in stage S's code, where the cap is tested first: a row that needed the whole cap is not taken as converged, the conservative choice, and the end words stay comparable with stage S |
| LOOSE | the continuation ended (three restarts made, or a restart with no iteration) with the gate above $10^{-5}$ and at most $10^{-3}$ |
| ABNORMAL | the continuation ended with the gate above $10^{-3}$ |
| CUT | the wall cap of S40.9 or the launcher's stop flag, the state saved |

A single stop at any gate above $10^{-5}$ restarts; LOOSE and ABNORMAL are words of a continuation that has ended. Only a CONVERGED row gives a word or enters the energy comparison (S.4, unchanged).

**The reads at each stop and the flag RESTART MOVED.** A fresh memory's first trial step has Euclidean length 1 in the optimizer's variables whatever the size of the gradient (plan time: a toy quadratic, not the action, gave a first trial step of norm 1.0000 at gradient norms from 12.8 down to $1.3 \times 10^{-5}$); the line search makes it unlikely that a restart lands that far, but nothing in the rule excludes it. So at the stop of every segment the row's record holds reader (k) on the five planes (pieces per plane, their classes, the core cluster's centroid) and $U$. A restart after which the pieces per plane or their classes differ from those at the stop before it, or the core cluster's centroid moved by more than 0.5 in any plane, is flagged RESTART MOVED. A row T with the flag reads no label (RESTART MOVED); a twin with it is not a reference; a K line with it gives "RES not read". The conservative choice: a word or a reference does not rest on a state that a restart moved.

**What is taken from `m5_57_relax.py`** ([M5.60](m5_60_task_details.md) § 1, the end rules; [`m5_57_relax.py`](../scripts/m5_57_relax.py)): the restart from the last iterate with a fresh memory, at most three, each logged; `ftol` 0 in the restarts, so that a restart stops on the gradient test, a failed line search or the cap rather than at the relative-reduction floor that stopped stage S; the relative-reduction message recognized in both spellings of the optimizer. As coded there, a restart that took no step ends the restarts only on an abnormal end, and a relative-reduction end at the same iteration restarts again; this addition ends the continuation on any restart with no iteration (its own rule, above). **What is not taken, and why.** The noise draw (no random input enters a row of this task, and the untilted seeds must stay exactly symmetric); K5 and CONVERGED (d) (a second relaxation from a perturbed end needs the noise); rule (b) and the second step (their bars are on ring radii and pair moments that this action does not carry); the minor torque (not a term here); the wall caps per row (the cap of S40.9 is one for the stage, as S.8). The gate of S.4 decides alone, whatever the message, as in stage S.

### S40.4 The symmetry of the step and the symmetric-step twin

**The decision.** The twins R-J40 run as in stage S (six components) and are the reference when they pass the test of S40.2; the symmetric-step twins R-J40-S run beside them and are the fallback reference, printed beside when R-J40 passes. The rows T keep the optimizer of stage S, so that their words compare with those of stage S.

**The step that keeps the symmetry.** L-BFGS-B steps along the gradient in the variables it is given. In the six stored components each off-diagonal entry counts once while it enters the matrix twice, so the step is $-\alpha (G_{11}, G_{22}, G_{33}, 2 G_{12}, 2 G_{13}, 2 G_{23})$ with $G = \partial U / \partial M$, and it does not commute with the eighth turn of the frame that the J line carries (S.11). In isometric components

```math
u = \big( m_{11}, \ m_{22}, \ m_{33}, \ \sqrt{2} \ m_{12}, \ \sqrt{2} \ m_{13}, \ \sqrt{2} \ m_{23} \big) , \qquad \lVert u \rVert^2 = \lVert M \rVert_F^2
```

a gradient step changes $M$ by $-\alpha G$. The symmetry of the J line acts on $u$ by an orthogonal map (a permutation of the nodes, which maps the grid, the held shell and the free nodes onto themselves, times a $6 \times 6$ rotation per node), and L-BFGS-B without bounds steps by inner products and linear combinations of iterates and gradients only (its `gtol` test reads a largest component, which sets when it stops, not where it steps), so from a symmetric seed every iterate is symmetric up to rounding. The rows R-J40-S run S40.3 in $u$ (the `gtol` of a restart on the gradient in $u$, which is at most the six-component gradient); their gate is read on the six-component gradient, as S.4. **Plan time** (one evaluation on each untilted seed, no descent): the defect $e_{\mathrm{sym}}$ of the step direction mapped back to $M$ is $2.1 \times 10^{-15}$ (spacing 0.3) and $3.2 \times 10^{-16}$ (0.25) in isometric components, equal to that of $G$ to the last bit, against 0.118 and 0.075 in six components (largest entry 0.167 and 0.106); at δ = 0.32, spacing 0.3, the probe reproduced S.11's 0.118, 0.167 and $2.1 \times 10^{-15}$.

| Row | What It Can Show | What It Cannot Show |
| --- | --- | --- |
| R-J40 (six components) | whether the symmetric state recovers from the optimizer's own push off it (order 0.1 on the record); as the reference, RES and the energy read compare with stage S | the relaxed symmetric state, if it does not return (then the test of S40.2 fails); the size of the push, which the optimizer sets |
| R-J40-S (isometric) | the relaxed J structure inside the symmetric sector, the state stage X's default crosses (X.5): its $U$, $r_c$, band and end word; with R-J40, whether both reach one state ($U$ within $10^{-6}$ relative, printed); as the fallback, a reference whose core stays on the axis by construction | stability: a symmetric end is a critical point that the symmetry protects, and may be a saddle; $e_{\mathrm{sym}}$ that stays at rounding shows nothing about stability. As the fallback, an energy read across two different steps |

**Printed for R-J40-S.** $e_{\mathrm{sym}}$ every 100 iterations; SYMMETRY KEPT if it stays at most $10^{-8}$ at every print, otherwise the first iteration above it (rounding grown by seven orders, a sign that the symmetric state repels along an asymmetric direction; the bar is the plan's); $U$ against R-J40 and against each row T of the spacing; $r_c$, $R_{\mathrm{in}}$, $R_{\mathrm{out}}$ by (l).

### S40.5 The controls at δ = 0.4

The rules of S.5 hold: three tries, only a defect of the script may change between tries, never a threshold or an input; a failing input must make its control fail, and a failure in another way is a deviation. Every control runs at δ = 0.4 at spacings 0.3 and 0.25, half-width 12, a node on the axis, on the unshifted inputs, under `--selftest` of the new reads script (S40.8), before any row. No threshold of S.5 changes.

**What the history takes from their blindness.** The readers were developed on these constructions at δ = 0.4 with every position shifted by 0.13, at these two spacings among others, with the blends of δ = 0.32 and 0.5 (K 0.66 and 0.95, I 1.26 and 1.23). The controls of S.5 at δ = 0.4 are therefore near copies of the development inputs: the blends chosen here for δ = 0.4 (K 0.85, I 1.25) lie between the development blends, and the positions differ from them by the shift of 0.13 only. A control not met still shows a defect; a control met shows less than in stage S, namely that the readers return the known answers on constructions close to those they were developed on, not that they were not fitted to them. What is new to the readers: the K blends 0.6 and 1.24 of the window (1.24 lies outside the development range), the three-line construction, the planes with different cross-sections, the twin test, and the controls CR and SY; no development run is made on them.

**The known answers at δ = 0.4** (plan time, both spacings alike unless stated).

| Control | What Depends On δ | The Answer At δ = 0.4 | Failing Input, Expected Way |
| --- | --- | --- | --- |
| H1 | nothing | I, J, K around, 1 beside, valid (least gap 0.384 to 0.400) | the frame without the sign choice: INVALID in five of six cases; at spacing 0.3 the K line reads I, valid (the way of S.16, item 5, now the expected way) |
| H5 | the core and $g_{\ast}$ | INVALID (least gap 0.0106 and 0.0138 against 0.2) | the gap bound removed: J |
| H8 | unchanged answers; its failing input was run at δ = 0.32 only | from 1.5 apart, I and K on radius 0.75, J around both; the single J line: one cluster, J | at δ = 0.4, the pair 1.0 apart: radius 1.5 about the I line reads J, valid (least gap 0.290 and 0.299) |
| H9 | the crossing radius of the branches (2.572) | K at radius 0.5 to 1.5, INVALID 2.0 to 3.5, J from 4.0 | the plain analytic J line: INVALID at 0.5, J from 1.0 |
| H10 | the blends, the seed's $e_{\mathrm{sym}}$, the positions of (5) and (6) | (1) SYMMETRIC HELD; (2) PIECE LEFT, I; (3), (4) at ε 0.1 and 0.3, (5) no label (ASYMMETRIC, NO PIECE); (6) PIECE LEFT, I, RES met on the twin ($r_c$ 0.531 and 0.536) | (3) a piece on its offset alone: PIECE LEFT (class 1); (5) core nearest the axis, no enclosure test: PIECE LEFT, K; (6) core nearest the axis (the second input): PIECE LEFT, K; RES about the box axis: $r_c$ 0.0 and 0.054 (0.3), 0.0 and 0.045 (0.25), UNRESOLVED |
| H10 (7), the window | the window | PIECE LEFT, I for $s$ = 2.5 to 9.0, no label at every other $s$ from 1.0 to 10.5 (WHOLE NOT READ at 9.5), at K radii 0.54 and 0.79; 2.0 to 9.0 at 0.38 | new: the whole read with no face margin: PIECE LEFT, I at $s$ = 9.5 |
| RC | the closed form | within 8 percent where the closed form is at least $h$ (all four cases): K $-2.2$ and $-2.0$ percent, I $+0.5$ and $-0.2$ | the first node along $+y$: off by 57 and 31 percent (K), 20 percent (I at 0.3); I at 0.25 is off by 0.1 percent and does not fail (as at δ = 0.32, S.16 item 6): the failing input fails if any checked case is off by more than 8 percent |

**The inputs of H10 at δ = 0.4.** The record has no relaxed line at δ = 0.4, so the blends are the plan's: the record's core radii interpolated linearly in δ, K 0.54 (blend 0.85) and I 1.04 (blend 1.25). The window is measured at three K radii, 0.38 (blend 0.6), 0.54 and 0.79 (blend 1.24, the δ = 0.5 record), and taken as the narrowest, **2.5 to 9.0**, a print of each piece as in stage S (S.16, item 1). Its outer edge rests on an exact equality at spacing 0.3: at $s$ = 9.5 the whole's circle reaches 11.5 to the last bit, 0.5 from the faces, and is not read by the inclusive comparison (S.10); at 0.25 the margin is 0.0054. (5): the core of the field of H9 at (0, 1.0) (at 1.5 its failing input does not fail). (6): K at (0, −0.6) with I at (0, 2.4), and K at (0, −1.5) with I at (0, 1.0), at the window's lower edge; the failing input "core nearest the axis" is read on the second, RES about the box axis on both.

**New controls.**

| Control | Input | The Answer It Must Return | An Input That Fails It | It Guards |
| --- | --- | --- | --- | --- |
| CR, the continuation | toy chains through the segment loop of `m5_63_s40_run.py` (below) | every end type of S40.3 exercised and classified as S40.3 states; each restart's first $U$ equal to the previous stop's $U$ bit for bit; the iteration count of the record equal to the sum over the segments; the restart settings in the log as S40.3 | an end word read from the message (CONVERGED only on an end by `gtol`); a restart from the seed instead of the last iterate | S40.3 |
| SY, the symmetric step | the untilted J seed at δ = 0.4, both spacings, one evaluation | $e_{\mathrm{sym}}$ of the isometric step at most $10^{-12}$ (plan time $2.1 \times 10^{-15}$, $3.2 \times 10^{-16}$) | the six-component step: above $10^{-3}$ (plan time 0.118, 0.075) | the rows R-J40-S |
| TW, the twin test | the analytic J line and the field of H9 as twins; a K core at (0, −0.1) with an I piece at (0, 5.6) as a twin | the first two pass (zero pieces, $e_{\mathrm{sym}}$ 0); the third fails (one piece per plane, $e_{\mathrm{sym}}$ 1.17) | CORE OFF AXIS alone: the third passes (core 0.09 and 0.10 from the axis), RES about the axis met | the reference twin |
| RW, the words of S40.6 | the constructions of S40.6 | the reads of that table at both spacings | the failing input named for each row of that table | every word at δ = 0.4 |

**CR's toy chains** (modeled on C0 of [M5.60](m5_60_task_details.md) § 3). Each runs the real segment loop and classifier of `m5_63_s40_run.py` on the analytic J line at δ = 0.2, half-width 4, spacing 0.5 ($N$ = 17), a field that no row or control reads, with a test-only setting that the script names in the record and refuses on any row.

| Chain | Test-Only Setting | The End Types It Must Exercise |
| --- | --- | --- |
| CR-a | segment 1 with `ftol` $10^{-6}$ | a relative-reduction stop above the gate; a restart with the settings of S40.3; CONVERGED at a restart's stop |
| CR-b | segment 1 with the optimizer's own limit of 15 iterations; a cap of 40 iterations | a stop by another message; a restart; CAPPED at 40 counted across the segments |
| CR-c | segment 1 with `ftol` $10^{-6}$; every restart's gradient handed to the optimizer with its sign flipped | a restart with no iteration ending the continuation; LOOSE or ABNORMAL by the gate |
| CR-d | the sign flipped from segment 1 | ABNORMAL from the seed (gate above $10^{-3}$) |
| CR-e | a deadline that falls after 10 iterations | CUT, the state saved |

CR fails if any of the end types named (CONVERGED at a stop, CAPPED across segments, a restart after a relative-reduction stop, a restart after another stop, a restart with no iteration, ABNORMAL, CUT) is not exercised. Its record is kept as the control record (local, `checkpoints/m5_63/s40/controls/`); nothing in it is a number of δ = 0.4, and its toy runs are the only relaxations of the controls.

### S40.6 Reachability of every word at δ = 0.4

Constructions only, no relaxation, at δ = 0.4, spacings 0.3 and 0.25, half-width 12, the five grid planes of (k) (at 0.3: $0, \pm 0.9, \pm 2.1$; at 0.25: $0, \pm 1, \pm 2$), the faces and the face margin of the whole as S.3; the blends of S40.5. Every read below was made at plan time and was the same at both spacings.

| Word Or Reason | Construction | Read | Failing Input, Its Read |
| --- | --- | --- | --- |
| PIECE LEFT, I | H10 (2), (6); H10 (7) at $s$ = 2.5 to 9.0 | PIECE LEFT, I | as H10 |
| SYMMETRIC HELD | H10 (1), the field of H9 ($e_{\mathrm{sym}} = 0$) | SYMMETRIC HELD | as H10 |
| ASYMMETRIC, NO PIECE | H10 (3), (4), (5) | no label | as H10 |
| PIECE IN SOME PLANES | K at (0, 0) with I at (0, 3) in the planes nearest $x = 0, \pm 1$; the field of H9 in the planes nearest $\pm 2$ | no label (pieces 1, 1, 1, 0, 0) | the plane $x = 0$ read alone: PIECE LEFT, I |
| SEVERAL PIECES | three parallel lines (below): J (blend 0.4) at (0, 4), K at (0, 0), K at (0, −4), and the same with the J at (0, −4); also I, K, I at ±3 and ±4 | no label (two pieces in every plane; the whole J on the first two, K on the others) | only the piece nearest the core counted: PIECE LEFT (class K, or J at 0.25 on the first) |
| WHOLE NOT J | K at (0, 0) with K at (0, 3): whole $-1$; K with J (blend 0.6) at (0, 3): whole I | no label | the whole taken as J unread: PIECE LEFT, K |
| PIECE CLASSES DIFFER | K with I at (0, 3) in the planes nearest $0, \pm 1$; K with J at (0, 3) in the planes nearest $\pm 2$ | no label (one piece per plane, classes I and J; also WHOLE NOT J) | |
| WHOLE NOT READ | H10 (7) at $s$ = 9.5 | no label | no face margin: PIECE LEFT, I |
| UNRESOLVED (RES) | K lines with blends 0.3, 0.4, 0.5 as the twin and K line | $r_c$ 0.159, 0.225, 0.304 at 0.3 and 0.164, 0.240, 0.311 at 0.25: not met, not met, met | RES at $r_c \ge h/2$: met on blend 0.4 |
| UNRESOLVED (CORE OFF AXIS) | as the twin, K at (0, −0.6) with I at (0, 2.4) | core cluster 0.60 from the axis: RES not read | the rule removed: RES read about the axis, $r_c$ 0.0, not met for the wrong reason |
| TWIN NOT SYMMETRIC | TW's third input | not a reference; RES and the read for stage X not read | as TW |
| The end words | CR | as CR | as CR |

**UNCLASSIFIED** (S.16, item 2) has no construction: by the code of `word_T`, five planes with one piece each and one class read PIECE LEFT, with several classes PIECE CLASSES DIFFER, with no piece SYMMETRIC HELD or ASYMMETRIC, NO PIECE, and every other count gives SEVERAL PIECES or PIECE IN SOME PLANES; UNCLASSIFIED is not reachable.

**The three-line construction** (new code). Lines along $x$ at $(0, s)$, $(0, 0)$, $(0, -s)$; the outer two each in its half-plane beyond $z = \pm s/2$ with an image across it (as `two_lines_x`); the middle one in the strip $\lvert z \rvert \le s/2$, its angle that of a line at $u = 1$ with its image at $u = -1$ under the conformal map $u = \exp(\pi (y + i z) / s)$ of the strip onto the half-plane $\mathrm{Re} \ u \gt 0$, so that every angle vanishes on the cell boundaries; each cell blended by its own line. Checked at plan time: K on radius 1.0 about the middle line, and K on radius 6 about all three (I, K, I).

**Not shown reachable.** PIECE LEFT with a class other than I: it needs a core cluster of class 1 or I holding the most K-kind nodes; no construction was made. A row that reads it is reported by the rule of S.7 with this limit beside it.

### S40.7 The read for stage X at δ = 0.4

At each spacing, S.7's read against the reference twin of S40.2: YES if both tilted rows and the reference ended CONVERGED and both tilted ends lie below the reference by more than $10^{-6}$ of its $U$; NO if all three are CONVERGED and they do not; not read otherwise (with the end words), or TWIN NOT SYMMETRIC. What each outcome sends to the next draft of stage X, which this addition does not write:

| Outcome At δ = 0.4 | What The Next Draft Of Stage X Takes |
| --- | --- |
| The word PIECE LEFT and YES at both spacings | by X.5 (EQ2, default) the J line of the J/K rows at δ = 0.4 is seeded with the tilt ε = 0.1 and reported as "the J structure relaxed from a seeded tilt"; that draft must show its crossing readers on a core set with an I piece, which no history of W4 holds (X.5) |
| Any other word, or NO, not read or TWIN NOT SYMMETRIC at a spacing | the untilted symmetric J structure, from the reference twin of each spacing (R-J40-S where it was the reference, stated as such) |
| RES met at both spacings | the spacings of the crossing at δ = 0.4 from the relaxed $r_c / (\gamma h)$ (X.3), with $r_c$ in spacings stated; the band edges $R_{\mathrm{in}}$, $R_{\mathrm{out}}$ of the reference twin feed the heights of X.6 and the planes of reader (f); R-K40 and R-I40 are the relaxed single lines |
| RES not met, or not read, at a spacing | the crossing at δ = 0.4 is not drafted at that spacing; a finer one is chosen in that draft from the radii read here |

### S40.8 The code and the records of stage S

**Reused unchanged.** `m5_42_eq42.py` (`Model`); `m5_62_e_run.py` (`udens`, the logger, the stop flag, the power guard); `m5_62_e_reads.py` (`holonomy`); `m5_62_e_seeds.py`; `m5_63_s_seeds.py` (`row_seed`, `line_x`, `two_lines_x`, `k_and_i`, `h9_M`, `h9_turned_M`, `tube_M`: all take δ as an argument); `m5_63_s_reads.py` (`clusters`, `reader_j`, `reader_k`, `read_planes`, `word_T`, `esym`, `reader_l`, `res_met`, `closed_rc`, `Ctx` and the control functions `c_h1`, `c_h5`, `c_h8`, `c_h9`, `c_rc`); `m5_63_s_run.py` (`energy_line`). Every file is in [`../scripts/`](../scripts/).

**How the stage S functions are run at δ = 0.4.** The control functions of `m5_63_s_reads.py` loop over the module tuple `COMBOS` of (δ, spacing) pairs, and reader (k) takes its window from the module table `WINDOW` keyed by δ; `m5_63_s_seeds.py` holds the H10 blends in `BLEND_K` and `BLEND_I`. The new reads script, in its own process only, rebinds `COMBOS` to ((0.4, 0.3), (0.4, 0.25)) and adds the δ = 0.4 entries to `WINDOW` (2.5 to 9.0), `BLEND_K` (0.85) and `BLEND_I` (1.25) before calling them; H8's failing input and H10, whose branches in the stage S code name δ = 0.32 and 0.5, are new functions with the inputs of S40.5. No stage S file is edited, so a stage S process sees its own values.

**New code.**

| File | What It Holds |
| --- | --- |
| `m5_63_s40_seeds.py` | the three-line construction; the cube with different cross-sections in the planes of (k) |
| `m5_63_s40_reads.py` | the δ = 0.4 entries above; RES with CORE OFF AXIS; the reference twin; the reads at a segment's stop and RESTART MOVED; the controls of S40.5 under `--selftest` (the stage S control functions at δ = 0.4, H8's failing input, H10 at δ = 0.4, the window at three radii and its failing input, SY, TW, RW) |
| `m5_63_s40_run.py` | the rows of S40.2 (`--row NAME --deadline EPOCH`); the segments and the continuation of S40.3 (a copy of `run_row` of `m5_63_s_run.py` with the optimizer's settings, the iteration offset and the restart as arguments); the isometric map of S40.4; CR (`--selftest-cr`, the only mode that accepts the test-only settings); the optional part (`--continue NAME`) |
| `m5_63_s40_report.py` | the reads, the words, the reference twin, RES, the read for stage X, the prints of S40.4; `m5_63_s40_summary.json`; for the optional part `m5_63_s40_cont_summary.json`; plots `m5_63_s40_*.png` |

**The records of stage S stay reproducible byte for byte.** No stage S script is edited. The new scripts write only under `checkpoints/m5_63/s40/` (local), [`../data/`](../data/) `m5_63_s40_*` and [`../plots/`](../plots/) `m5_63_s40_*`; they open the end fields of stage S read-only (the optional part) and never write under `checkpoints/m5_63/s/`. The commands of S.19 read the same inputs and give the same bytes. The test runs of the new run code are CR's toy chains on δ = 0.2, never a field at δ = 0.4 or an end of stage S.

**Equation-to-code map, at the findings.** As S.18, for the new terms: the continuation, the isometric map, the reference twin, CORE OFF AXIS, RESTART MOVED, the three-line construction.

### S40.9 The machine, the cap and the cut

Each row and the control set is one single-threaded process (thread variables set to 1 before NumPy loads), queued on the launcher of M5.62 under label E, names `S63_2NN_<ROW>` (stage S used `S63_101` to `S63_124`), with `--deadline` the cap below; the queue command has the form of stage S's. Twelve rows at δ = 0.4, $N$ = 81 and 97, the class of record of stage S's rows at δ = 0.32 (492 to 3920 iterations at those $N$), each bounded by 10000 iterations over its segments; the optional part adds seven rows of the same class. **Slots:** four asked; the launcher may lend idle slots inside the shared ceiling of twelve (S.16, item 10). **Queue:** the controls; R-K40-030, R-J40-030, R-J40-030-S, R-K40-025, R-J40-025, R-J40-025-S; T-J40-030-a, -b, T-J40-025-a, -b; R-I40-030, R-I40-025; then the optional part, if its go is given. **Cap:** 12 hours of wall time from the go of this addition, the optional part included (the plan's choice). At the cap the rows not finished are cut from the end of the queue: the optional part first, then R-I40-025 and R-I40-030, the rows T at 0.25, the rows T at 0.3, the rows R at 0.25 (R-J40-025-S first), the rows R at 0.3 (R-J40-030-S first). A cut row reads CUT; a word, a reference, RES or a read that needed it reads no label (cap); a print that needed it is not printed. Sub-agents: one builder, one numbers check on a different model, one adversarial audit in a fresh context with a neutral brief.

### S40.10 Optional part: the seven LOOSE rows of stage S, continued

*A go can include or leave out this part; nothing of it runs without its explicit mention in the go.*

**What runs.** T-J50-0375-b, R-J32-030, R-J32-025, T-J32-030-a, T-J32-030-b, T-J32-025-a, T-J32-025-b, each continued from its stored end of stage S (read-only) by the restarts of S40.3 (segment 1 is stage S's own run; up to three restarts; the iteration count of stage S counted against the cap of 10000; the reads at each stop and RESTART MOVED as S40.3), named `C-<row>`. Their reads use the stage S readers unchanged, with the windows of δ = 0.32 and 0.5; at δ = 0.32 the continued twins are taken as the reference by the test of S40.2, and RES is read again with them and the stored K lines R-K32 (CONVERGED in stage S).

**Not blind.** This part was written with the ends of the seven rows and their prints known (S.11 to S.14): every tilted one reads one I piece in all five planes, the whole J, its end below its twin, and the twins sit on the axis. Under the continuation they are expected to read as they printed. A word they give therefore says less than a word fixed before the run: it says that the stopped ends, continued under a rule chosen after seeing them, reach the gate with the reads they printed, or do not. The rows at δ = 0.4 stay blind: none of them ran before this section was written.

**What could change and what could not.**

| Could Change | Could Not Change |
| --- | --- |
| the end words of the seven rows; the words of T-J50-0375-b and of the four rows T at δ = 0.32; the words at (0.5, 0.375), (0.32, 0.3), (0.32, 0.25); the words at δ = 0.5 and δ = 0.32; the reads for stage X at those spacings; the $r_c$ of the twins at δ = 0.32 and so, in principle, RES there | the controls of S.10; the five rows that ended CONVERGED and the four stored rows at δ = 0.5; RES at δ = 0.5; the word at (0.5, 0.5); the scores of S.15, made by the letter of stage S |

**Where the reads go.** The findings S.10 to S.19 stay as written. The reads of this part go in a new section, `THE LOOSE ROWS OF STAGE S, CONTINUED`, each word printed beside the stage S word it would replace, marked not blind, with its own summary JSON; no line above that section is edited.

### S40.11 Registered expectations of the drafter

Marked as the drafter's; no script uses them; scored by the letter of the rows.

| # | Expectation | Confidence | Contradicted By |
| --- | --- | --- | --- |
| EX12 | RES is met at both spacings at δ = 0.4 | 80 percent | RES not met or not read at a spacing |
| EX13 | the word at δ = 0.4 is PIECE LEFT, I | 50 percent | any other word at δ = 0.4 |
| EX14 | all twelve rows at δ = 0.4 end CONVERGED, none flagged RESTART MOVED | 50 percent | any row LOOSE, ABNORMAL, CAPPED or CUT, or a flag |
| EX15 | R-J40 is the reference at both spacings, with its $U$ within $10^{-6}$ relative of R-J40-S | 60 percent | R-J40-S or nothing is the reference at a spacing, or $U$ off by more |
| EX16 | the read for stage X is YES at both spacings | 45 percent | NO, not read or TWIN NOT SYMMETRIC at a spacing |
| EX17 | (optional part) all seven continued rows end CONVERGED | 50 percent | any of them not CONVERGED |

### S40.12 Faults, blindspot pass, deviations, not computed

**Faults of stage S this addition answers.**

1. Seven of twelve ends stopped above the gate by the optimizer's own test and gave no word: the continuation of S40.3, declared before the run, with a word for every stop.
2. The six-component step breaks the J symmetry, so the twins were not protected relaxations: the reference twin's test, the symmetric-step twin as its fallback (S40.2, S40.4), CORE OFF AXIS.
3. The readers were developed on the control constructions at δ = 0.4: stated in S40.5, with what is new to them.
4. A smoke run relaxed a seed at δ = 0.4: its files exist and were not read; the test runs of the new code are CR's toy chains on δ = 0.2 only.
5. H10 (7) had no failing input (S.16, item 7): the whole read with no face margin.
6. H8's failing input ran at δ = 0.32 only: it runs at δ = 0.4.
7. A failing input that failed in another way (S.16, items 5 and 6): the way seen at plan time is the expected way, and RC's failing input is stated as failing on any checked case.
8. RES with a twin that is not CONVERGED (S.16, item 11): RES on ends that are CONVERGED or LOOSE, the end words beside, written before the run.
9. Lent slots beyond the four of S.8 (S.16, item 10): allowed inside the ceiling of twelve.
10. The reason at a spacing when a size reads no label for its own end word (S.16, item 13): the size's own reason is given; TILT-DEPENDENT only when both sizes give words that differ.

**Blindspot pass.**

| Family | Where It Lives Here | Guard |
| --- | --- | --- |
| Unvalidated instrument | the continuation; the isometric step; the reference twin; CORE OFF AXIS; the three-line construction | CR on the real loop; SY and the print of $e_{\mathrm{sym}}$ on R-J40-S; TW; RW with a failing input per word |
| Artifact read as result | a word set by where the optimizer stopped or where a restart's first step landed; a window set by the plan's blends; energies of ends that did not converge; a twin pushed off its symmetry by the step | the gate decides alone, segment 1's end word printed beside, RESTART MOVED; the window at three core radii; only CONVERGED ends compared; the reference twin's test |
| A check that cannot fail | SY on the seed shows the map, not the run | the print of $e_{\mathrm{sym}}$ along R-J40-S |
| Resolution mistaken for accuracy | RES at 0.3, with a margin of 12 to 25 percent on the record's floors | two spacings; the radii read by (l) with its bias; no fallback, stated |
| A diagnostic outside its regime | the window measured with no ring; a tilted end at δ = 0.4 that keeps a ring; the window's outer edge on an exact equality at 0.3 | the ring clearance printed per piece (S.3 (k)); the equality stated |
| Controls near their development inputs | every control of S.5 at δ = 0.4 | stated (S40.5); no threshold changed |

**Deviations.** None at the plan; anything forced off it takes the conservative option and is logged here.

**Not computed.** A relaxation at δ = 0.4 at plan time, so the relaxed core radius at δ = 0.4 (interpolated only) and the basis of the gate of S.4 at δ = 0.4 (read on the stored J ends at 0.32 and 0.5 only); a third spacing; the symmetric step on the rows T, the K lines or the I lines; tilts of other forms or sizes; faces other than held; PIECE LEFT with a class other than I; any dynamics; any row of stage X.

### S40.13 Amendment of 2026-12-01: the print of the box (written while the rows of S40.2 ran; frozen before its own rows)

**Why.** The author's answer of 2026-12-01, 15:23 UTC ([discussioncomment-20057093](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20057093)), asks for one print at δ = 0.4: "the I line sits 4.7 from the core in a half-box of 12 with held faces, so that distance may be set by the box", and a second half-box, or the energy against the distance between the core and the line, "would tell a bound pair from a pair pushed apart until the faces stop it" (evidence, not resolution). This amendment adds rows and prints. It changes no word, no rule, no row and no script of S40.1 to S40.12, and the word at δ = 0.4 does not depend on it.

**Not blind where it is not.** It was written after the ends of stage S at δ = 0.5 and 0.32 were known (the piece 4.67 to 4.76 and 5.64 to 5.72 from the core, S.14) and while the rows of S40.2 ran. It is blind to their outcome only in that nothing of them was read: no output, log or end of a row of S40.2 was opened for it.

**The rows.** The tilted J line of S40.2 at δ = 0.4, spacing 0.3, ε = 0.1, and its untilted twin, each in two more half-boxes: **9** ($N$ = 61) and **18** ($N$ = 121), both with a node on the axis. The half-box 12 is read from T-J40-030-a and the reference twin of spacing 0.3 in S40.2, not rerun (R-J40-030-S where it was the reference, the energy print then marked as across two steps). Rows: T-J40-030-a-H09, R-J40-030-H09, T-J40-030-a-H18, R-J40-030-H18. Seeds by `row_seed` with the box's half-width: the tilt's factor $\cos^2(\pi x / 2H)$ stretches with the box along $x$ and vanishes on its end faces, its width 5 across the line is fixed, and $e_{\mathrm{sym}}$ of the seed is 0.0603 in all three boxes; at half-width 9 the tilt reaches 0.0039 rad at the lateral faces before they are held (0.0003 at 12). Faces, optimizer, end rule and continuation as the rows T of S40.2 (S40.3). **Why two boxes.** A larger box shows whether the piece moves out with the faces, a smaller one whether it is pressed in; with 12 between them, three points tell a distance that stays from one that follows the box or the faces. **No symmetric-step twin:** each box's twin passes the test of S40.2 or the energy print of that box reads "not printed (TWIN NOT SYMMETRIC)"; the distances need no twin, and two more rows, one at $N$ = 121, would serve a print.

**A piece, for these prints.** A cluster other than the core cluster that meets the tests (1) to (3) of reader (k) (not enclosed, at least 1.0 from the core cluster's centroid, a class I, J or K on its circles), with no candidate radius: the radius 10 of (k) would drop a piece that the faces pushed out (at plan time, at half-width 18, an I line at 10.7 to 16.0 from the core reads as a piece, class I, under this rule). **Near a face.** A cluster within about 1.5 of a lateral face has no class: its circles of radius 0.75 and 1.0 are invalid there and the circle of 1.5 leaves the grid (control BX, first run, below). Such a cluster is not a piece; it is printed as "cluster at a face, no class" with its centroid, $d$, $a$ and $f$.

**The prints** (each row at its end; read only on the grid planes, no interpolation).

| Print | Definition |
| --- | --- |
| The planes of the reading | the grid planes nearest $x = kH/6$, $k = 0, \pm 1, \pm 2$, by index without repeats: $0, \pm 1.5, \pm 3.0$ (9); $0, \pm 2.1, \pm 3.9$ (12); $0, \pm 3.0, \pm 6.0$ (18); printed |
| Per plane | the core cluster (most K-kind nodes, as (k)) and each piece: $d = \lVert c_{\mathrm{piece}} - c_{\mathrm{core}} \rVert$, $a = \lVert c \rVert$ (to the axis), $f = H - \max(\lvert c_y \rvert, \lvert c_z \rvert)$ (to the nearest lateral face), the piece's class |
| $d_H$, $f_H$, $q_H$ | the means of $d$, of the piece's $f$, and of the core cluster's $a$ over the planes of the reading |
| The bow (print) | the same per plane at $k = \pm 3, \pm 4, \pm 5$ as well, against $x / H$; a plateau is $d$ within 0.3 of $d_H$ on every plane of the reading |
| The energy | $U_T - U_R$ in each box; per unit length on the middle half $\lvert x \rvert \le H/2$ (S.11's trapezoid, divided by $H$), comparable across boxes; also on S.11's slab $\lvert x \rvert \le 6$, comparable with stage S at half-width 12 only (at 9 that slab comes within 3 of the pinned end faces) |
| Beside | reader (k) on its five planes (pieces, classes, the whole) with the window this box measured (below) in place of `WINDOW`; $r_c$ of the twin by (l). No word: RES is not read in the new boxes |

**What depends on the half-width.** The distance prints do not (every cluster is read). In reader (k), the face margin of the whole ($H - 0.5$) and the candidate radius 10 set its window: measured at plan time on K (blend 0.85) at the origin and I (blend 1.25) at $(0, s)$, PIECE LEFT, I from 2.5 to 6.0 at half-width 9 and from 2.5 to 9.5 at 18.

**Control BX** (before the rows; each part guards one print, and a part not met means no such print from that box). Plan-time answers, both new boxes and the box of 12 at spacing 0.3:

| Part | Input | Answer, Tolerance | Failing Input |
| --- | --- | --- | --- |
| Distances | K at $(0, -1.5)$, I at $(0, s)$, $s$ from 2.0 to $H - 1.5$, and $s = H - 1$ | $d = s + 1.5$, $a = s$, $f = H - s$, each within 0.05 (plan time 0.003), for $s$ to $H - 1.5$; at $s = H - 1$ no piece, and the cluster printed as at a face with its centroid within 0.05 of $s$ | $d$ from the box axis: off by 1.5 |
| The planes and $d_H$ | K at the origin, I at $(0, 3 + 2 \cos^2(\pi x / 2H))$, plane by plane | $d_H$ = the mean of that position over the planes of the reading, within 0.05 (plan time: read 4.7457, 4.7485, 4.7457 against 4.7464, 4.7501, 4.7464) | the plane $x = 0$ alone: 4.9976 |
| The energy | the untilted seed | middle-half energy per length 2.5110, 2.5381, 2.5763 (H = 9, 12, 18), within $10^{-4}$ relative | divided by $2H$: half |
| The window | as measured above | as above | at half-width 9 and 12, the whole read with no face margin (S40.5); at 18, where the candidate radius sets the edge, the candidate radius removed (not run at plan time) |

**The readings** (not words; read only when both rows of every box ended CONVERGED, no row carries RESTART MOVED, every plane of the reading holds exactly one piece in every box, and $q_H$ agrees between the boxes within 0.3, else "not read" with the reason).

| Reading | Rule | Basis |
| --- | --- | --- |
| UNCHANGED | $\lvert d_9 - d_{12} \rvert \le 0.3$ and $\lvert d_{18} - d_{12} \rvert \le 0.3$ | one spacing, the plan's; the construction reads $d$ within 0.003 and the record's spread over the planes of one end is 0.08 |
| SCALES WITH THE BOX | $\lvert d_H / d_{12} - H / 12 \rvert \le 0.1$ for $H$ = 9 and 18 | none beyond separating it from the others |
| FACE-SET | $\lvert f_9 - f_{12} \rvert \le 0.3$ and $\lvert f_{18} - f_{12} \rvert \le 0.3$; if at 9 a plane of the reading holds no piece apart from the core (a face-set piece would lie about 3 nearer it), read on 12 and 18 alone and said so | one spacing, the plan's. This is the outcome the author's sentence names: "pushed apart until the faces stop it" |
| IN BETWEEN | none of the three | |

**They cannot hold together where a piece can be read.** With $q_H$ fixed within 0.3, UNCHANGED and FACE-SET exclude each other (the box changes by 3 and 6, the bars allow 0.6); UNCHANGED and SCALES both hold only for $d_{12} \le 0.75$, below the least distance of a piece (1.0); SCALES and FACE-SET both hold only for $d_{12} \ge 9.0$, a piece within about 3 of the face at 12: there the reading is "not read (TWO READINGS)", with FACE-NEAR printed. **FACE-NEAR** (a flag): a piece within 2.0 of a lateral face in any box (about two core radii of the I line on record, 1.02 to 1.05).

**A cluster at a face.** A box in which a plane of the reading holds a cluster at a face with no class, and no piece, gives "not read (CLUSTER AT A FACE)", with the distances of that cluster printed: a line driven to the face itself is seen and reported, and is not read as FACE-SET.

**Ends and flags.** A row not CONVERGED, or flagged RESTART MOVED, prints its distances with its end word or flag beside and enters no reading. The energy print of a box needs both ends CONVERGED; otherwise it is printed in parentheses, a print only; a LOOSE twin that passes the symmetry test leaves it in parentheses and the distances unaffected.

**The author's other option.** The energy at a held distance needs a hold, which no script of this task has: not computed. Two by-products are printed and decide nothing: $U$ against $d$ at the stops of each row stored by S40.3 (one to four points of one descent, none at a held distance), and the middle-half energy difference per length against $d_H$ over the three boxes (each point in its own box).

**Code, queue, cap.** New files `m5_63_s40_box_run.py`, `m5_63_s40_box_reads.py` (the piece without radius, the prints, BX under `--selftest`) and `m5_63_s40_box_report.py` (`m5_63_s40_box_summary.json`), importing the s40 and stage S scripts unchanged; no existing script is edited. Queued on the launcher of M5.62 after the rows of S40.2 and the optional part, names `S63_3NN_<ROW>`, in the order T-J40-030-a-H18, T-J40-030-a-H09, R-J40-030-H18, R-J40-030-H09; four slots asked. Cap: 8 hours of wall time from the go of this amendment (the plan's). At the cap rows are cut from the end of the queue (the twins first, so the distances outlive the energies); a cut row reads CUT and what needed it is not printed or not read. A row at $N$ = 121 is a new class for this task (about 3.3 times the nodes of $N$ = 81).

**Registered expectations of the drafter.** EX18: the reading is UNCHANGED, 45 percent (contradicted by any other reading or "not read"). EX19: both tilted rows in the new boxes end CONVERGED, 55 percent.

**What it does not show.** One spacing, one tilt size, one δ; the end faces pin the bowed piece in every box, so SCALES WITH THE BOX does not tell the end faces from the lateral ones; no distance held fixed; no continuum limit; nothing at δ = 0.32 or 0.5.

**Corrected before its commit (2026-12-01).** The first run of control BX, on its constructions alone, was made before this amendment was public and before any row of it. Its distances part was not met as first written ($s$ to $H - 1$: at $s = H - 1$ the cluster has no class within 1 of a face, in all three boxes), and the failing input of its window part did not fail at half-width 18 (the candidate radius, not the face margin, sets the edge there). The range of that part, the rule for a cluster at a face, the reading "not read (CLUSTER AT A FACE)" and the failing input at 18 were then written as they stand above. That run is try 1 of BX on record; BX under the text above is try 2. Nothing else of the amendment changed, and no relaxation had run.

## FINDINGS OF STAGE S AT δ = 0.4 (2026-12-01)

> What the record holds. Every control of S40.5 was met at the first try, and every failing input failed (one in another way than the plan states), except the failing input of SEVERAL PIECES on its two I, K, I constructions, where it reads no label and the control did not check it (S40.20). All twelve rows at δ = 0.4 ended, none cut or capped and none flagged RESTART MOVED: seven CONVERGED (the two K lines, the two I lines, both twins at spacing 0.3 and T-J40-030-a), five LOOSE (T-J40-030-b, both twins at spacing 0.25, both rows T at 0.25), every LOOSE end after its restarts. RES is met at both spacings: the reference twins are the six-component twins R-J40-030 (CONVERGED) and R-J40-025 (LOOSE), with K-like cores of $r_c$ = 0.483 and 0.482 (1.61 and 1.93 spacings) and K lines of 0.493 and 0.491. On T-J40-030-a, the one tilted row with a word, the K-like core sits 0.43 to 0.45 from the axis and one I piece lies 5.01 to 5.10 from it in all five planes, the whole reading J; the three other tilted ends, LOOSE, print the same reads (the core 0.43 to 0.46 from the axis, the piece 5.01 to 5.11 from it), prints that give no word. **T-J40-030-a reads PIECE LEFT, I**; the four other rows T read no label (LOOSE), so the word at each spacing is no label. **The word at δ = 0.4 is no label.** EX12 and EX15 are borne out; EX13, EX14 and EX16 are contradicted.

All numbers below are read from [`m5_63_s40_summary.json`](../data/m5_63_s40_summary.json), written by `m5_63_s40_report.py` from the end files of the rows, and from the control records of `m5_63_s40_reads.py --selftest` and `m5_63_s40_run.py --selftest-cr`. The choices the plan names as its own (the spacings, the interpolations of the core radius, the continuation, the reference twin's test, CORE OFF AXIS, the bar of SYMMETRY KEPT, and the choices of stage S it carries) are the plan's, not the author's; so are the readings this run took where the plan was silent (S40.20).

### S40.14 The controls

Every control of S40.5 ran at δ = 0.4 at the spacings 0.3 and 0.25 on grids of half-width 12 with a node on the axis, on the unshifted inputs, under `--selftest` of [`m5_63_s40_reads.py`](../scripts/m5_63_s40_reads.py) (CR under `--selftest-cr` of [`m5_63_s40_run.py`](../scripts/m5_63_s40_run.py)), before any row was queued. Each was met at the first try. Between the controls and the rows only the timing mode of the run script changed (S40.20, item 2); the report script was written while the rows ran and edited once after the first end had been read, in its plotting code only (S40.20, item 12).

| Control | Result | Tries | Deciding Numbers | Failing Input, As Run |
| --- | --- | --- | --- | --- |
| H1, one line | met | 1 | I, J, K around (radius 3) and 1 beside (radius 1.5 at distance 3), valid, at both spacings; least gap 0.384 to 0.400, largest step 0.26 degrees | the frame without the sign choice: INVALID in five of six cases (steps 39 to 120 degrees); at spacing 0.3 the K line read I, valid (the expected way) |
| H5, a melted core | met | 1 | INVALID on the circle of radius 0.3 (least gap 0.0106 and 0.0138 against 0.2) | the gap bound removed: J at both spacings |
| H8, the pieces | met | 1 | from 1.5 apart, I and K on the circles of radius 0.75 and J around both, at both spacings (16 of 16 cases: the seven separations 1.0 to 4.0 and the single J line, at each spacing; at 1.0 a circle may read INVALID); the single J line: one cluster, J on radius 0.75 | the pair 1.0 apart: the circle of radius 1.5 about the I line reads J, valid (least gap 0.290 and 0.299) |
| H9, a rank exchange | met | 1 | K at radius 0.5 to 1.5, INVALID 2.0 to 3.5, J 4.0 to 6.0 (the branches cross at 2.572), at both spacings | the plain analytic J line: INVALID at 0.5, J from 1.0 |
| H10, the static row | met | 1 | (1) SYMMETRIC HELD ($e_{\mathrm{sym}}$ 0); (2) PIECE LEFT, I; (3), (4) at ε = 0.1 and 0.3, (5) no label, ASYMMETRIC, NO PIECE ($e_{\mathrm{sym}}$ 0.400, 0.129 to 0.385, 1.06); (6) PIECE LEFT, I on both inputs, RES met on the twin ($r_c$ 0.531 and 0.536); $e_{\mathrm{sym}}$ of the seed 0.0603 (ε = 0.1) and 0.182 (ε = 0.3) at both spacings | (3) a piece on its offset alone: PIECE LEFT, class 1; (5) core nearest the axis, no enclosure test: PIECE LEFT, K; (6) core nearest the axis: PIECE LEFT, K; RES about the box axis: $r_c$ 0.0 and 0.054 (0.3), 0.0 and 0.045 (0.25), UNRESOLVED |
| H10 (7), the window at three core radii | met | 1 | K blends 0.6, 0.85, 1.24: PIECE LEFT, I for $s$ = 2.0 to 9.0 (blend 0.6) and 2.5 to 9.0 (0.85, 1.24), no label at every other $s$ from 1.0 to 10.5, WHOLE NOT READ at 9.5 (the whole's circle reaches 11.5 to the last bit at spacing 0.3, 11.5054 at 0.25) | the whole read with no face margin: PIECE LEFT, I at $s$ = 9.5, at all three blends and both spacings |
| RC, the core radius | met | 1 | K $-2.2$ and $-2.0$ percent, I $+0.5$ and $-0.2$ percent (closed forms 0.382 and 0.4995, all four checked) | the first node along $+y$: K off by 57 and 31 percent, I by 20 percent at spacing 0.3; I at 0.25 off by 0.09 percent (as at δ = 0.32) |
| SY, the symmetric step | met | 1 | $e_{\mathrm{sym}}$ of the isometric step $2.1 \times 10^{-15}$ (spacing 0.3) and $3.0 \times 10^{-16}$ (0.25), equal to that of $\partial U / \partial M$ to rounding | the six-component step: 0.118 and 0.075 (largest entry 0.167 and 0.106) |
| TW, the twin test | met | 1 | the analytic J line and the field of H9 pass (zero pieces, $e_{\mathrm{sym}}$ 0); the K core at (0, −0.1) with the I piece at (0, 5.6) fails (one piece per plane, $e_{\mathrm{sym}}$ 1.166) | CORE OFF AXIS alone: the third passes (core 0.090 and 0.101 from the axis), RES about the axis met ($r_c$ 0.525 and 0.530) |
| RW, the words of S40.6 | met | 1 | every read of the table of S40.6 at both spacings (below) | each failing input of the table failed, one in another way (S40.20, item 1), except that of SEVERAL PIECES on the two I, K, I constructions: there it reads no label (WHOLE NOT J) and the control did not check it (S40.20, item 11) |
| CR, the continuation | met | 1 | five toy chains (the analytic J line at δ = 0.2, half-width 4, spacing 0.5): CR-a CONVERGED after a restart (segment 1 stopped by the relative-reduction test at gate $2.9 \times 10^{-2}$; the restart by the gradient test at $9.6 \times 10^{-7}$); CR-b CAPPED at 40 (15 + 25); CR-c ABNORMAL (gate $2.9 \times 10^{-2}$; the second restart made no iteration); CR-d ABNORMAL from the seed (gate 2.61); CR-e CUT at iteration 25, the state saved. Every restart's first $U$ equal to the previous stop's $U$ bit for bit; the iteration counts equal the sums over the segments; the restart settings as S40.3; all seven end types exercised | the end word read from the message: CR-c and CR-d end ABNORMAL at an abnormal message with no restart, and a restart with no iteration is not exercised; the restart from the seed: first $U$ 17.977 against the stop's 5.532 (CR-a) |

**The reads of RW** (S40.6; the same at both spacings unless stated).

| Word Or Reason | Read | Failing Input, Its Read |
| --- | --- | --- |
| PIECE IN SOME PLANES | no label, pieces 1, 1, 1, 0, 0 | the plane $x = 0$ read alone: PIECE LEFT, I |
| SEVERAL PIECES (four three-line constructions) | no label, two pieces in every plane; the whole J on the J/K/K pair of constructions, K on I, K, I at ±3 and ±4; K on radius 1.0 about the middle line; on radius 6 about all three, J on the two J/K/K constructions and K on the two I, K, I | only the piece nearest the core counted: PIECE LEFT, class K (J at spacing 0.25 on the first construction) on the first two; no label on I, K, I (WHOLE NOT J) |
| WHOLE NOT J | no label; the whole $-1$ (K with K) and I (K with J) | the whole taken as J unread: PIECE LEFT, K (K with K) and PIECE LEFT, J (K with J) |
| PIECE CLASSES DIFFER | no label, one piece per plane, classes I and J, also WHOLE NOT J | |
| WHOLE NOT READ | no label | no face margin: PIECE LEFT, I |
| UNRESOLVED (RES) | K lines with blends 0.3, 0.4, 0.5 as the twin and the K line: $r_c$ 0.159, 0.225, 0.304 (0.3) and 0.164, 0.240, 0.311 (0.25): not met, not met, met | RES at $r_c \ge h/2$: met on blend 0.4 |
| UNRESOLVED (CORE OFF AXIS) | the core cluster 0.600 (0.3) and 0.601 (0.25) from the axis: RES not read | the rule removed: RES read about the axis, $r_c$ 0.0, not met |
| TWIN NOT SYMMETRIC | TW's third input: not a reference; RES and the read for stage X not read | as TW |

### S40.15 The rows and how they ended

L-BFGS-B on `m5_42_eq42.Model` at $J = 0$, δ = 0.4, half-width 12, $L_1 = 0.03$, $\kappa = v = 1$, the outer shell held at the untilted analytic line, under the continuation of S40.3: segment 1 is stage S's optimizer (memory 20, `ftol` $10^{-15}$, `gtol` 0); at each stop above the gate of $10^{-5}$ a restart from the last iterate with a fresh memory (`ftol` 0, `gtol` $10^{-6} h^3$), at most three. The gate is $\max \lvert \partial U / \partial m \rvert / h^3$ on the six-component gradient. The rows R-J40-*-S step in isometric components (S40.4). "Segment 1 (S.4)" is the end word stage S's rule would have given at segment 1's stop, printed for comparison.

| Row | Spacing ($N$) | Step | End | Gate | Iterations | Restarts (Iterations Each) | Segment 1 (S.4) | $U$ Seed | $U$ End | Energy Per Length | $e_{\mathrm{sym}}$ Seed | $e_{\mathrm{sym}}$ End |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R-K40-030 | 0.3 (81) | six | CONVERGED | $3.1 \times 10^{-6}$ | 426 | 0 | CONVERGED | 11.4691 | 4.902101 | 0.196958 |  |  |
| R-J40-030 | 0.3 (81) | six | CONVERGED | $2.7 \times 10^{-6}$ | 931 | 0 | CONVERGED | 60.9142 | 13.256288 | 0.452789 | $1.7 \times 10^{-15}$ | $2.95 \times 10^{-6}$ |
| R-J40-030-S | 0.3 (81) | isometric | CONVERGED | $4.6 \times 10^{-6}$ | 592 | 0 | CONVERGED | 60.9142 | 13.256288 | 0.452789 | $1.7 \times 10^{-15}$ | $2.1 \times 10^{-7}$ |
| R-K40-025 | 0.25 (97) | six | CONVERGED | $6.9 \times 10^{-6}$ | 574 | 1 (58) | LOOSE | 11.5658 | 4.900354 | 0.197167 |  |  |
| R-J40-025 | 0.25 (97) | six | LOOSE | $1.004 \times 10^{-5}$ | 1159 | 3 (48, 3, 4) | LOOSE | 61.6236 | 13.236318 | 0.453052 | $5 \times 10^{-16}$ | $5.37 \times 10^{-6}$ |
| R-J40-025-S | 0.25 (97) | isometric | LOOSE | $2.43 \times 10^{-5}$ | 728 | 3 (15, 3, 1) | LOOSE | 61.6236 | 13.236318 | 0.453052 | $5 \times 10^{-16}$ | $8.2 \times 10^{-7}$ |
| T-J40-030-a | 0.3 (81) | six | CONVERGED | $9.94 \times 10^{-6}$ | 3238 | 1 (6) | LOOSE | 60.9249 | 11.845743 | 0.352037 | 0.0603 | 0.5427 |
| T-J40-030-b | 0.3 (81) | six | LOOSE | $2.66 \times 10^{-5}$ | 3001 | 2 (130, 0) | LOOSE | 61.0107 | 11.845743 | 0.352037 | 0.1817 | 0.5427 |
| T-J40-025-a | 0.25 (97) | six | LOOSE | $3.00 \times 10^{-5}$ | 4268 | 3 (2, 2, 1) | LOOSE | 61.6344 | 11.825169 | 0.352254 | 0.0603 | 0.5427 |
| T-J40-025-b | 0.25 (97) | six | LOOSE | $3.36 \times 10^{-5}$ | 3818 | 1 (0) | LOOSE | 61.7203 | 11.825169 | 0.352254 | 0.1816 | 0.5427 |
| R-I40-030 | 0.3 (81) | six | CONVERGED | $2.7 \times 10^{-6}$ | 370 | 0 | CONVERGED | 2.3278 | 1.365523 | 0.055144 |  |  |
| R-I40-025 | 0.25 (97) | six | CONVERGED | $7.8 \times 10^{-7}$ | 422 | 0 | CONVERGED | 2.3488 | 1.365701 | 0.055165 |  |  |

The energy per length is the trapezoid over the planes of the slab $\lvert x \rvert \le 6$, end planes at half weight, over 12. $e_{\mathrm{sym}}$ measures the J symmetry (S.3 (k)) and is left blank for the K and I lines. No row was cut, capped or relaunched, and none was flagged RESTART MOVED: at every stop after a restart the pieces per plane, their classes and the core cluster's centroid (within 0.5) were those of the stop before, and every restart's first $U$ equaled the previous stop's $U$ bit for bit. Every stop of every segment was by the relative-reduction test or an abnormal line search, never by the gradient test of a restart. Where a row needed restarts, they lowered $U$ by at most $10^{-11}$ of its value.

**The twins and the symmetric step.** Both six-component twins left the symmetric state and returned (S.11 showed the same at δ = 0.32): from seeds with $e_{\mathrm{sym}}$ of $1.7 \times 10^{-15}$ and $5 \times 10^{-16}$, R-J40-030 read 0.092 at iteration 100 and R-J40-025 0.113, then decayed to $2.95 \times 10^{-6}$ and $5.37 \times 10^{-6}$ at their ends. The isometric twins R-J40-030-S and R-J40-025-S stepped in a direction that keeps the symmetry to rounding (control SY), and still read $e_{\mathrm{sym}}$ of $3.8 \times 10^{-3}$ and $7.5 \times 10^{-3}$ at iteration 100, then decayed to $2.1 \times 10^{-7}$ and $8.2 \times 10^{-7}$ at their ends. By S40.4 their print is not SYMMETRY KEPT: **the defect first exceeded $10^{-8}$ at iteration 100 on both**, the earliest print. A diagnostic outside the plan (S40.20, item 5) showed the same on a toy at δ = 0.2: the isometric step keeps the defect at rounding ($5 \times 10^{-16}$ to $1.6 \times 10^{-14}$) for the first 20 iterations, then it grows from $4.9 \times 10^{-15}$ at iteration 20 to $2.8 \times 10^{-4}$ at iteration 100, not at a uniform rate ($1.2 \times 10^{-11}$ at 50, $2.8 \times 10^{-9}$ at 60), and reads $1.8 \times 10^{-4}$ at 120; the six-component step reads $2.9 \times 10^{-2}$ at the first iteration. Rounding grown by twelve orders and then decayed is what the bar of S40.4 was written to flag; the plan's sentence for it ("a sign that the symmetric state repels along an asymmetric direction") is the plan's reading, and the decay afterwards is printed beside it. Both pairs reached one state: $U$ of R-J40-*-S differs from that of R-J40-* by $-8.7 \times 10^{-13}$ (spacing 0.3) and $-1.4 \times 10^{-12}$ (0.25), relative.

| Iteration | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 | 1100 | End |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R-J40-030 | 0.092 | 0.044 | 0.015 | 0.0027 | 0.0018 | $2.8 \times 10^{-4}$ | $3.2 \times 10^{-5}$ | $1.9 \times 10^{-5}$ | $4.4 \times 10^{-6}$ |  |  | $2.95 \times 10^{-6}$ (931) |
| R-J40-030-S | 0.0038 | $7.8 \times 10^{-4}$ | $1.8 \times 10^{-4}$ | $2.9 \times 10^{-6}$ | $1.4 \times 10^{-6}$ |  |  |  |  |  |  | $2.1 \times 10^{-7}$ (592) |
| R-J40-025 | 0.113 | 0.055 | 0.031 | 0.012 | 0.0028 | 0.0020 | $4.9 \times 10^{-4}$ | $1.3 \times 10^{-4}$ | $3.8 \times 10^{-5}$ | $1.9 \times 10^{-5}$ | $7.3 \times 10^{-6}$ | $5.37 \times 10^{-6}$ (1159) |
| R-J40-025-S | 0.0075 | $6.8 \times 10^{-4}$ | $2.4 \times 10^{-4}$ | $3.3 \times 10^{-5}$ | $3.6 \times 10^{-6}$ | $1.6 \times 10^{-6}$ | $8.3 \times 10^{-7}$ |  |  |  |  | $8.2 \times 10^{-7}$ (728) |

![e_sym against the iteration: the rows T over their seed value (left; dotted, the bar of SYMMETRIC HELD) and the twins in six and isometric components (right; dotted, the twin test's bar 0.0060 and the bar 1e-8 of SYMMETRY KEPT)](../plots/m5_63_s40_esym.png)

The cross-sections of every row in the five planes of reader (k), with the start (the seed at ε = 0.3, whose least gap equals the untilted line's) and the symmetry defect per node in the plane $x = 0$:

![delta = 0.4, spacing 0.3: the least gap in the five planes of the seed and of the seven ends, and the symmetry defect per node](../plots/m5_63_s40_cross_030.png)

![delta = 0.4, spacing 0.25: the same](../plots/m5_63_s40_cross_025.png)

### S40.16 The reference twin, RES and the core radius in spacings

The test of S40.2 (end CONVERGED or LOOSE, no RESTART MOVED, zero pieces in every one of the five planes, $e_{\mathrm{sym}}$ at most 0.0060):

| Spacing | Twin | End | Pieces Per Plane | $e_{\mathrm{sym}}$ | Test | Reference |
| --- | --- | --- | --- | --- | --- | --- |
| 0.3 | R-J40-030 | CONVERGED | 0, 0, 0, 0, 0 | $2.95 \times 10^{-6}$ | passed | R-J40-030 |
| 0.3 | R-J40-030-S | CONVERGED | 0, 0, 0, 0, 0 | $2.1 \times 10^{-7}$ | passed | (the fallback, not needed) |
| 0.25 | R-J40-025 | LOOSE (gate $1.004 \times 10^{-5}$) | 0, 0, 0, 0, 0 | $5.37 \times 10^{-6}$ | passed | R-J40-025 |
| 0.25 | R-J40-025-S | LOOSE (gate $2.43 \times 10^{-5}$) | 0, 0, 0, 0, 0 | $8.2 \times 10^{-7}$ | passed | (the fallback, not needed) |

In every plane of each twin the core cluster (9 nodes, all of K kind) sits on the axis and the ring around it (324 to 340 nodes at spacing 0.3, 480 to 488 at 0.25, of I kind) is enclosed and is no piece.

RES by (l) about the box axis on the reference twin and on R-K40, with CORE OFF AXIS (the core cluster of (k) in the plane $x = 0$ within 0.5 of the axis):

| Spacing | Twin: $r_c$ ($r_c / h$), End | K Line: $r_c$ ($r_c / h$), End | Cores From The Axis (Twin, K) | Twin's Band, $R_{\mathrm{in}}$ To $R_{\mathrm{out}}$ (Width Over $2h$) | RES |
| --- | --- | --- | --- | --- | --- |
| 0.3 | 0.4831 (1.61), CONVERGED | 0.4926 (1.64), CONVERGED | $1.4 \times 10^{-6}$, $1.7 \times 10^{-9}$ | 3.206 to 4.469 (2.11) | met |
| 0.25 | 0.4820 (1.93), LOOSE | 0.4912 (1.96), CONVERGED | $2.0 \times 10^{-7}$, $7 \times 10^{-11}$ | 3.206 to 4.469 (2.53) | met; the twin ended LOOSE |

**The core radius in spacings** (the author's condition, S40.2), against the plan's references:

| Line | Spacing | Closed Form Of The Seed's Blend | Two Interpolations | Read By (l) At The End | In Spacings | Core Diameter In Spacings |
| --- | --- | --- | --- | --- | --- | --- |
| K line | 0.3 | 0.382 | 0.50, 0.54 | 0.4926 | 1.64 | 3.3 |
| K line | 0.25 | 0.382 | 0.50, 0.54 | 0.4912 | 1.96 | 3.9 |
| Twin (its K-like core) | 0.3 | 0.382 | 0.475, 0.51 | 0.4831 | 1.61 | 3.2 |
| Twin (its K-like core) | 0.25 | 0.382 | 0.475, 0.51 | 0.4820 | 1.93 | 3.9 |
| I line | 0.3 | 0.4995 | about 1.04 | 1.0199 | 3.40 | 6.8 |
| I line | 0.25 | 0.4995 | about 1.04 | 1.0189 | 4.08 | 8.2 |
| Tilted J (its core cluster, a print) | 0.3, 0.25 | | | 0.4843 (both spacings, about the core cluster's centroid) | | |

The relaxed K-like radii lie 1.26 to 1.29 times the closed form of the seed's blend and 0.91 to 1.02 of the plan's interpolations: the twins' cores (0.482, 0.483) lie between the twin's two interpolations (0.475, 0.51), and the K lines (0.491, 0.493) below both of the K line's (0.50, 0.54). The reader's bias on K-like cores is downward (RC: $-2.2$ and $-2.0$ percent at δ = 0.4), so RES withholds rather than passes.

![The azimuthal mean of the least gap against the radius about the box axis, plane x = 0: the twins (six components and isometric, overlapping), the K and I lines (g* solid, r = h dotted)](../plots/m5_63_s40_gap_profiles.png)

### S40.17 The words

**The rows T**, by the rule of S.7 with the reasons of the addition (RESTART MOVED, RES not met or not read, TWIN NOT SYMMETRIC; S40.2, S40.3). Values in parentheses are prints from ends that give no word.

| Row | End | RES | Pieces Per Plane | Piece Class | Whole | $e_{\mathrm{sym}}$ End Over Seed | Word |
| --- | --- | --- | --- | --- | --- | --- | --- |
| T-J40-030-a | CONVERGED | met | 1, 1, 1, 1, 1 | I in all | J, valid, in all | 9.00 | PIECE LEFT, I |
| T-J40-030-b | LOOSE | met | (1, 1, 1, 1, 1) | (I) | (J) | 2.99 | no label (LOOSE) |
| T-J40-025-a | LOOSE | met | (1, 1, 1, 1, 1) | (I) | (J) | 9.00 | no label (LOOSE) |
| T-J40-025-b | LOOSE | met | (1, 1, 1, 1, 1) | (I) | (J) | 2.99 | no label (LOOSE) |

| Spacing | Word At The Spacing | Rule |
| --- | --- | --- |
| 0.3 | no label | the size ε = 0.3 reads no label (LOOSE); the size ε = 0.1 reads PIECE LEFT, I |
| 0.25 | no label | both sizes read no label (LOOSE) |

**The word at δ = 0.4: no label** (neither spacing gives a word; the word stands only if the two agree). Beside it, unscored, as part E's amendment ruled (E.16): "A split of J is expected" (the author, 2026-11-29); it names no row, time or separation. **Not shown reachable** (S40.6): PIECE LEFT with a class other than I; no end read it.

**The margins.** The one word of a row, PIECE LEFT, I on T-J40-030-a, rests on a gate of $9.94 \times 10^{-6}$, 0.6 percent under the bar of $10^{-5}$, reached by its first restart: 6 iterations that ended by the relative-reduction test (with `ftol` 0, an iteration that did not lower $U$), after segment 1 had stopped at $2.08 \times 10^{-5}$. Its sibling at ε = 0.3 is the same state ($U$ equal to $1.4 \times 10^{-11}$ relative, every distance of reader (k) equal to 0.001) and stopped at $2.66 \times 10^{-5}$ (LOOSE). The reference twin R-J40-025 missed the gate by 0.4 percent ($1.004 \times 10^{-5}$, LOOSE); S40.2 reads RES on a LOOSE twin, so RES at 0.25 does not rest on that margin. The word at δ = 0.4 does not rest on either margin: with T-J40-030-a LOOSE, both spacings would still read no label.

**Per plane, reader (k)** (the ranges run over the five planes; centroids $(y, z)$):

| Rows | Core Cluster: Distance From Axis (K-Kind Nodes) | CORE MOVED | The Piece: Distance From Core, Class, Enclosed (Nodes), Centroid | In The Window | Ring | The Whole |
| --- | --- | --- | --- | --- | --- | --- |
| T-J40-030-a (CONVERGED) | 0.433 to 0.453, along $+y$ (8) | no | one: 5.011 to 5.095, I, no (34 to 36, I kind); centroid at $y = -4.58$ to $-4.64$ | yes (2.5 to 9.0) | none | J, valid, radius 4.32 to 4.34 |
| T-J40-030-b (LOOSE, a print) | (0.433 to 0.453, along $+y$ (8)) | (no) | (one: 5.011 to 5.095, I, no (34 to 36)) | (yes) | (none) | (J, valid, radius 4.32 to 4.34) |
| T-J40-025-a, -b (LOOSE, prints) | (0.449 to 0.464, along $+y$ (10)) | (no) | (one: 5.038 to 5.105, I, no (49 to 51); $y = -4.59$ to $-4.64$) | (yes) | (none) | (J, valid, radius 4.22 to 4.43) |
| twins R-J40 and R-J40-S (all four) | 0.000 (9) | no | the ring: 0.00 from the core, NOT READ, enclosed (324 to 488, I kind) |  | one | J, valid |
| K lines (both) | 0.000 (9) | no | none |  | none |  |
| I lines (both) | 0.000 (0; the core cluster by its distance to the axis, 37 and 49 nodes) | no | none |  | none |  |

**Print (j)** on the planes nearest $\pm 2$ (alike on the two planes; classes only, as S.14): on every tilted end (a read on T-J40-030-a, prints on the three LOOSE ends) two clusters, the I piece (34 to 51 nodes, none of K kind) with class I on radius 1.5 and the core (8 or 10 nodes, all of K kind) with class K on radius 0.75; on the twins, the ring NOT RESOLVED and the core K on radius 0.75; on the K lines one cluster, K; on the I lines one cluster, I on radius 1.5. The five planes of every tilted end read alike, and the two sizes of each pair read alike to 0.001 in every distance.

### S40.18 The read for stage X and the prints of S40.4

**The read for stage X** (S40.7: against the reference twin; YES if both tilted rows and the reference ended CONVERGED and both tilted ends lie below it by more than $10^{-6}$ of its $U$). Values in parentheses involve an end that is not CONVERGED and are prints only.

| Spacing | Reference | $(U_T - U_R) / U_R$, ε = 0.1 And 0.3 | Per Length, ε = 0.1 And 0.3 | Read |
| --- | --- | --- | --- | --- |
| 0.3 | R-J40-030 (CONVERGED) | $-0.106406$, ($-0.106406$) | $-0.222515$, ($-0.222515$) | not read (the row at ε = 0.3 LOOSE) |
| 0.25 | R-J40-025 (LOOSE) | ($-0.106612$), ($-0.106612$) | ($-0.222487$), ($-0.222487$) | not read (both rows and the reference LOOSE) |

By the table of S40.7, an outcome other than "the word PIECE LEFT and YES at both spacings" sends the untilted symmetric J structure, from the reference twin of each spacing (here R-J40-030 and R-J40-025, both six-component), to the next draft of stage X; RES met at both spacings sends the relaxed radii above ($r_c$ 0.48 of the twin, 1.6 and 1.9 spacings; the band 3.21 to 4.47) and R-K40, R-I40 as the relaxed single lines. That draft is not written here.

**The prints of S40.4.** R-J40-*-S: the defect first above $10^{-8}$ at iteration 100 at both spacings (not SYMMETRY KEPT); $U$ against R-J40: $-8.7 \times 10^{-13}$ and $-1.4 \times 10^{-12}$, relative; $U$ of the rows T against R-J40-*-S: $-0.106406$ (both sizes, spacing 0.3) and $-0.106612$ (both, 0.25), relative; $r_c$, $R_{\mathrm{in}}$, $R_{\mathrm{out}}$ equal to the six-component twin's to $10^{-5}$ (0.4831, 3.2060, 4.4694 at 0.3; 0.4820, 3.2058, 4.4686 at 0.25).

**The relaxed single lines, for stage X** (printed; decide nothing): R-K40-030 and R-K40-025 CONVERGED, $U$ 4.902101 and 4.900354, $r_c$ 0.4926 and 0.4912; R-I40-030 and R-I40-025 CONVERGED, $U$ 1.365523 and 1.365701, $r_c$ 1.0199 and 1.0189 (one cluster of I kind, class I on radius 1.5).

### S40.19 The expectations

The addition carries no registered prediction of the author with a number or a probability; "A split of J is expected" is quoted beside the word, unscored. The registered expectations of the drafter, by the letter of the rows:

| # | Expectation | Confidence | Outcome | Score |
| --- | --- | --- | --- | --- |
| EX12 | RES is met at both spacings at δ = 0.4 | 80 percent | met at both ($r_c / h$ 1.61 and 1.64 at 0.3; 1.93 and 1.96 at 0.25) | borne out |
| EX13 | the word at δ = 0.4 is PIECE LEFT, I | 50 percent | no label | contradicted |
| EX14 | all twelve rows end CONVERGED, none flagged RESTART MOVED | 50 percent | seven CONVERGED, five LOOSE; no flag | contradicted |
| EX15 | R-J40 is the reference at both spacings, with its $U$ within $10^{-6}$ relative of R-J40-S | 60 percent | R-J40 at both; $U$ within $8.7 \times 10^{-13}$ and $1.4 \times 10^{-12}$ | borne out |
| EX16 | the read for stage X is YES at both spacings | 45 percent | not read at both (LOOSE ends) | contradicted |

### S40.20 Deviations

1. RW, WHOLE NOT J, failing input "the whole taken as J unread": the plan names its read "PIECE LEFT, K". On K with K at (0, 3) it read PIECE LEFT, K; on K with J (blend 0.6) at (0, 3) it read PIECE LEFT, J, the piece being the J line. The failing input failed on both; on the second in another way than the plan states.
2. The timing mode `--time` of `m5_63_s40_run.py` was changed after the controls ran: it evaluated a K line at δ = 0.4 and now evaluates at δ = 0.2, so that no field at δ = 0.4 is computed outside a row (S40.8). The mode is part of no control or row.
3. TW: the core of the third input reads 0.090 (spacing 0.3) and 0.101 (0.25) from the axis, the plan's "0.09 and 0.10".
4. CR-c: the first restart with the gradient's sign flipped made one iteration ($U$ lowered by $4 \times 10^{-15}$) before an abnormal stop; the restart with no iteration that ended the continuation was the second. Every end type CR names was exercised, and the chain ended ABNORMAL by the gate ($2.9 \times 10^{-2}$), as S40.3 gives.
5. A diagnostic outside the plan: after R-J40-030-S printed $e_{\mathrm{sym}}$ $3.8 \times 10^{-3}$ at iteration 100, a standalone script (not the run code of this addition; no field at δ = 0.4; no output of a row read) relaxed the analytic J line at δ = 0.2, half-width 8, spacing 0.5, for 120 iterations in isometric and in six components, reading $e_{\mathrm{sym}}$ along the way. Its first output kept a one-line summary only, so at the fold of the checks it was run again, once, exactly as before (single-threaded; it prints iterations 1 to 20 and every tenth), and the output was stored beside the script; the rerun reproduced the numbers of the first run digit for digit. Isometric: at rounding ($5.0 \times 10^{-16}$ to $1.6 \times 10^{-14}$) for the first 20 iterations ($4.9 \times 10^{-15}$ at 20); then $6.7 \times 10^{-13}$ at 30, $1.2 \times 10^{-11}$ at 50, $2.8 \times 10^{-9}$ at 60, $1.1 \times 10^{-7}$ at 80, $2.8 \times 10^{-4}$ at 100 and $1.8 \times 10^{-4}$ at 120, a growth by eleven orders from iteration 20 to 100, not at a uniform rate; six components: $2.9 \times 10^{-2}$ at the first iteration and 0.028 to 0.164 throughout. It was made to tell a defect of the isometric map from rounding amplified by the descent; nothing in the rows or the rules changed after it.
6. The stricter of the two bars written in S40.2 for the twin test was coded: 0.0060, where one tenth of the seed's defect is 0.00603. No twin's $e_{\mathrm{sym}}$ lies between them (the four twins end at $2.1 \times 10^{-7}$ to $5.4 \times 10^{-6}$).
7. S.8's four slots: the launcher lent idle slots inside the shared ceiling of twelve (allowed by S40.9); eleven rows of this addition ran at once at the start.
8. The reasons at a spacing follow S40.12, item 10: a size that reads no label for its own end word gives that reason (LOOSE); TILT-DEPENDENT only when both sizes give words that differ.
9. The window of reader (k) and the ring clearance are printed per piece and do not filter the word, as in stage S (S.16, item 1); every piece of the tilted ends lies inside the window 2.5 to 9.0, with no ring.
10. R-K40-025 and T-J40-030-a reached the gate only by the continuation (segment 1 ended LOOSE by S.4: gates $1.4 \times 10^{-5}$ and $2.08 \times 10^{-5}$); under stage S's end rule they would have read LOOSE. This is the continuation working as S40.3 declares it, printed so that the end words compare with stage S.
11. A reading that the plan's table does not list: in RW, the failing input of SEVERAL PIECES (only the piece nearest the core counted) reads no label (WHOLE NOT J) on the two I, K, I constructions at both spacings, since their whole reads K; the control checks it only on the two J/K/K constructions, where it reads PIECE LEFT. The failing input does not fail on the I, K, I constructions, and the control was not shown able to fail there.
12. Script edits after a row's end was read. The report script `m5_63_s40_report.py` was written while the rows ran, before any row ended; its first run, on the first ended row (R-I40-030), wrote that row's reads by the stage S reader `read_row_end` (unchanged); it was then edited once, in its plotting code only: in the cross-section plots, the panel of the symmetry defect is replaced by a note for the K and I lines. At the fold of the checks, the label of the bar $10^{-8}$ in the plot of $e_{\mathrm{sym}}$ was moved off its axis tick. No read, word or number depends on either edit; the summaries regenerated after the fold are byte-identical to those before it. The edits of `m5_63_s40_box_report.py` are listed in S40.37.
13. "Enclosed" for the twins' rings: S.3 (k) defines a candidate as enclosed when the node nearest its centroid lies in a hole of another cluster. The ring's centroid lies on the axis, whose node is a node of the core cluster itself; the code, as in stage S, reads "enclosed" as lying inside the filled region of another cluster, that cluster's own nodes included, and so prints the rings as enclosed. No count or word depends on it: the ring lies 0.00 from the core, below the least distance of a piece (1.0), and reads no class.

### S40.21 What this does not show

The limits of S.1, S.17 and S40.1 stand. The action is that of S.2 with toy parameters on half-width 12 with the faces held, so a word holds on this lattice action and not in a continuum limit. The faces are held at the untilted analytic line, so a piece that leaves is a bowed piece between held ends, read in five planes within $\lvert x \rvert \le 2.1$. One tilt form at two sizes. The continuation of S40.3 changes how an optimizer stop is followed, not the gate: five of the twelve rows ended above the gate after their restarts, by stops at which $U$ no longer decreased, and give no word; what is printed of them is not a word. The two sizes of each tilted pair reached the same end ($U$ equal to $1.4 \times 10^{-11}$ at spacing 0.3 and $5.7 \times 10^{-12}$ at 0.25 relative), which does not show that this state is the only one a tilt reaches. The one word of a row rests on a gate 0.6 percent under the bar (T-J40-030-a, $9.94 \times 10^{-6}$, by a restart of 6 iterations), while its sibling at ε = 0.3, the same state, stopped at $2.66 \times 10^{-5}$; the reference twin at spacing 0.25 missed the gate by 0.4 percent. The symmetric-step twins show the relaxed symmetric state, not its stability; their defect grew from rounding to $10^{-3}$ in the first 100 iterations and decayed afterwards, so a symmetric end is reached from both steps, and nothing here measures the curvature of the symmetric state along an asymmetric direction. The core radii at δ = 0.4 are read on relaxed ends at two spacings only; no third spacing was staged or needed. Not computed: a relaxation at δ = 0.4 before this run; a third spacing; the symmetric step on the rows T, the K lines or the I lines; tilts of other forms or sizes; faces other than held; PIECE LEFT with a class other than I; any dynamics; any row of stage X.

### S40.22 Equation-to-code map (new code)

The terms of stage S are mapped in S.18 and used unchanged. New in this addition:

| Term | Function | File |
| --- | --- | --- |
| The delta = 0.4 entries of the stage S tables (`COMBOS`, the window 2.5 to 9.0, the H10 blends K 0.85, I 1.25), set in this process only | module header | [`m5_63_s40_reads.py`](../scripts/m5_63_s40_reads.py) |
| The continuation of S40.3: segment 1, a stop, the gate at a stop, the restart from the last iterate with a fresh memory (`ftol` 0, `gtol` $10^{-6} h^3$), at most three, the end on a restart with no iteration, CAPPED, LOOSE, ABNORMAL, CUT | `run_cont`, `restart_settings`, `end_word_stop`, `end_word_final` | [`m5_63_s40_run.py`](../scripts/m5_63_s40_run.py) |
| The isometric components $u = (m_{11}, m_{22}, m_{33}, \sqrt{2} \ m_{12}, \sqrt{2} \ m_{13}, \sqrt{2} \ m_{23})$ and the gradient in $u$ | `SCALE`, `m6_of` and `fun` inside `run_cont` | [`m5_63_s40_run.py`](../scripts/m5_63_s40_run.py) |
| The reads at a stop (reader (k) on the five planes) and RESTART MOVED | `stop_reads`, `restart_moved` | [`m5_63_s40_reads.py`](../scripts/m5_63_s40_reads.py) |
| The reference twin (end CONVERGED or LOOSE, no RESTART MOVED, zero pieces, $e_{\mathrm{sym}} \le 0.0060$) | `twin_test` | [`m5_63_s40_reads.py`](../scripts/m5_63_s40_reads.py) |
| RES at δ = 0.4 with CORE OFF AXIS | `res40`, `core_distance` | [`m5_63_s40_reads.py`](../scripts/m5_63_s40_reads.py) |
| The word of a row T with the reasons of the addition; the read for stage X of S40.7; the prints of S40.4 | `word_row`, `stage_x_read`, `main_rows` | [`m5_63_s40_report.py`](../scripts/m5_63_s40_report.py) |
| The optional part: segment 1 taken from stage S's end, the restarts, the reads with the stage S windows | `do_continue`, `run_cont` (`prior`), `main_cont` | [`m5_63_s40_run.py`](../scripts/m5_63_s40_run.py), [`m5_63_s40_report.py`](../scripts/m5_63_s40_report.py) |
| The three-line construction (the conformal map $u = \exp(\pi (y + i z) / s)$ of the middle strip) | `three_lines_x`, `_half_line` | [`m5_63_s40_seeds.py`](../scripts/m5_63_s40_seeds.py) |
| The cube with different cross-sections | `mixed_cube` | [`m5_63_s40_seeds.py`](../scripts/m5_63_s40_seeds.py) |
| The controls of S40.5 | `c_h1`, `c_h5`, `c_h8`, `c_h9`, `c_h10`, `c_h10w`, `c_rc`, `c_sy`, `c_tw`, `c_rw` | [`m5_63_s40_reads.py`](../scripts/m5_63_s40_reads.py) |
| Control CR (the toy chains, the independent replay of S40.3, the end types) | `cr_run`, `cr_expected`, `cr_types` | [`m5_63_s40_run.py`](../scripts/m5_63_s40_run.py) |

### S40.23 The local arrays and their regeneration

The end fields, the checkpoints and the reads stay local under `checkpoints/m5_63/s40/` (not tracked). Every command runs from the repository root with `R = openwave/xperiments/m5_liquid_crystal/research`, one thread per process; the deadline is the cap of S40.9 (any later epoch reproduces a row that ended before it).

| Array | Command |
| --- | --- |
| `checkpoints/m5_63/s40/rows/<row>/end.npz` (the end field and its axis), `stop.npz` (the last stop, in the optimizer's variables) and `<row>.end.json`, for each of the twelve rows of S40.2 | `python -I R/scripts/m5_63_s40_run.py --row <row> --deadline <epoch>` |
| `checkpoints/m5_63/s40/cont/C-<row>/end.npz`, `stop.npz` and `C-<row>.end.json`, for each of the seven rows of S40.10 (they read the ends of stage S, read-only) | `python -I R/scripts/m5_63_s40_run.py --continue <row> --deadline <epoch>` |
| the control records `checkpoints/m5_63/s40/controls/selftest_try1.json` and `cr_try1.json` (CR's toy fields under `controls/cr/`) | `python -I R/scripts/m5_63_s40_reads.py --selftest --out <file>`; `python -I R/scripts/m5_63_s40_run.py --selftest-cr --out <file>` |
| the reads `checkpoints/m5_63/s40/reads/<row>.json`, the summaries and the plots | `python -I R/scripts/m5_63_s40_report.py` and `python -I R/scripts/m5_63_s40_report.py --cont` (they reuse the reads already written) |

## THE LOOSE ROWS OF STAGE S, CONTINUED (2026-12-01)

> What the record holds (not blind: S40.10 was written with these ends and their prints known). The seven rows of stage S that ended LOOSE were continued from their stored ends by the restarts of S40.3. Two reached the gate: C-T-J50-0375-b (one restart of 6 iterations, gate $8.5 \times 10^{-7}$) and C-T-J32-030-a (two restarts, gate $7.2 \times 10^{-6}$). Five ended LOOSE again, each continuation ending on a restart that made no iteration or after three restarts, with gates from $1.0 \times 10^{-5}$ to $4.4 \times 10^{-5}$. No restart moved a read. **The word at (0.5, 0.375) is PIECE LEFT, I, and with it the word at δ = 0.5 is PIECE LEFT, I** (both spacings), where stage S read no label. At δ = 0.32 the continued twins pass the test of S40.2, RES is met at both spacings, and the word stays no label (LOOSE). EX17 is contradicted.

All numbers below are read from [`m5_63_s40_cont_summary.json`](../data/m5_63_s40_cont_summary.json), written by `m5_63_s40_report.py --cont` from the end files of the continued rows. Each continued row is named `C-<row>`. Its segment 1 is stage S's own run (its iterations, message and gate as stage S recorded them); the restarts start from the stored end, bit for bit, and the iteration count of stage S counts against the cap of 10000. The reads use the readers of stage S unchanged, with the windows of δ = 0.32 and 0.5. The rule of the continuation (S40.3) and the use of the continued twins as the reference at δ = 0.32 are the plan's, chosen after the ends of stage S were known.

### S40.24 The continued rows and how they ended

| Row | Stage S End (Gate, Iterations) | The Restarts (Iterations, Stop, Gate) | End | Gate | Iterations In Total | $U$ Change From Stage S (Relative) |
| --- | --- | --- | --- | --- | --- | --- |
| C-T-J50-0375-b | LOOSE ($2.25 \times 10^{-5}$, 2422) | 6, gradient test, $8.5 \times 10^{-7}$ | CONVERGED | $8.5 \times 10^{-7}$ | 2428 | $-1.1 \times 10^{-13}$ |
| C-R-J32-030 | LOOSE ($1.00042 \times 10^{-5}$, 1061) | 0, abnormal line search, $1.00042 \times 10^{-5}$ | LOOSE | $1.00042 \times 10^{-5}$ | 1061 | 0 |
| C-R-J32-025 | LOOSE ($4.43 \times 10^{-5}$, 1235) | 2, abnormal, $4.43 \times 10^{-5}$; 0, abnormal | LOOSE | $4.43 \times 10^{-5}$ | 1237 | $-1.6 \times 10^{-14}$ |
| C-T-J32-030-a | LOOSE ($1.82 \times 10^{-5}$, 2782) | 128, relative reduction, $1.86 \times 10^{-5}$; 2, abnormal, $7.2 \times 10^{-6}$ | CONVERGED | $7.2 \times 10^{-6}$ | 2912 | $-9.0 \times 10^{-12}$ |
| C-T-J32-030-b | LOOSE ($1.31 \times 10^{-4}$, 2672) | 180, abnormal, $1.87 \times 10^{-5}$; 0, abnormal | LOOSE | $1.87 \times 10^{-5}$ | 2852 | $-2.2 \times 10^{-11}$ |
| C-T-J32-025-a | LOOSE ($3.25 \times 10^{-5}$, 3791) | 7, relative reduction, $2.35 \times 10^{-5}$; 30, abnormal, $1.25 \times 10^{-5}$; 2, abnormal, $1.25 \times 10^{-5}$ | LOOSE | $1.25 \times 10^{-5}$ | 3830 | $-1.4 \times 10^{-12}$ |
| C-T-J32-025-b | LOOSE ($1.45 \times 10^{-5}$, 3920) | 13, relative reduction, $2.02 \times 10^{-5}$; 0, abnormal | LOOSE | $2.02 \times 10^{-5}$ | 3933 | $-4.1 \times 10^{-13}$ |

A stop "relative reduction" in a restart, run with `ftol` 0, is an iteration that did not lower $U$ at all. In every restart the first $U$ equaled the $U$ of the stop before it, bit for bit. No restart was flagged RESTART MOVED: at every stop the pieces per plane, their classes and the core cluster's centroid (within 0.5) were those of the stop before. No continued row was cut, capped or relaunched. Every $U$ moved by at most $2.2 \times 10^{-11}$ of its value; the reads of the continued ends match the prints of stage S (S.14): on the tilted ends one I piece per plane, 4.69 to 4.76 from the core at δ = 0.5 (core 1.40 to 1.43 from the axis) and 5.64 to 5.72 at δ = 0.32 (core 0.104 to 0.115 from the axis), the whole J, valid, in all five planes; the twins with zero pieces and their cores on the axis.

![The continued row at delta = 0.5, spacing 0.375: the stage S end (the start) and the continued end, in the five planes of reader (k), with the symmetry defect per node](../plots/m5_63_s40_cont_cross_50_0375.png)

![The continued rows at delta = 0.32, spacing 0.3: the stage S end of T-J32-030-a (the start) and the three continued ends](../plots/m5_63_s40_cont_cross_32_030.png)

![The continued rows at delta = 0.32, spacing 0.25: the same](../plots/m5_63_s40_cont_cross_32_025.png)

### S40.25 The reference twins and RES at δ = 0.32

S40.10 takes the continued twins as the reference at δ = 0.32 by the test of S40.2 (end CONVERGED or LOOSE, no RESTART MOVED, zero pieces in every plane, $e_{\mathrm{sym}}$ at most one tenth of the seed's at ε = 0.1 of that spacing), and reads RES again with them and the stored K lines R-K32 (CONVERGED in stage S), by the RES of S40.2 (CORE OFF AXIS included).

| Spacing | Twin: End, Pieces, $e_{\mathrm{sym}}$ (Bar) | Reference | Twin: $r_c$ ($r_c / h$) | K Line: $r_c$ ($r_c / h$), End | Cores From The Axis (Twin, K) | RES |
| --- | --- | --- | --- | --- | --- | --- |
| 0.3 | LOOSE; 0 in every plane; $2.6 \times 10^{-6}$ (0.00684) | C-R-J32-030 | 0.3366 (1.12) | 0.3383 (1.13), CONVERGED | $4.8 \times 10^{-7}$, $4.8 \times 10^{-9}$ | met |
| 0.25 | LOOSE; 0 in every plane; $7.4 \times 10^{-6}$ (0.00683) | C-R-J32-025 | 0.3379 (1.35) | 0.3396 (1.36), CONVERGED | $3.1 \times 10^{-7}$, $9.2 \times 10^{-9}$ | met |

RES at δ = 0.32 reads as in stage S (S.12). At δ = 0.5 RES stands as stage S read it (S40.10: it could not change); the stored twin R-J50-0375 passes the same test (zero pieces, $e_{\mathrm{sym}}$ $1.7 \times 10^{-6}$).

### S40.26 The words, beside those of stage S

| Row | Stage S Word | Word Continued | Pieces Per Plane | Piece Class | Whole | $e_{\mathrm{sym}}$ End Over Seed |
| --- | --- | --- | --- | --- | --- | --- |
| C-T-J50-0375-b | no label (LOOSE) | PIECE LEFT, I | 1, 1, 1, 1, 1 | I in all | J, valid, in all | 4.29 |
| C-T-J32-030-a | no label (LOOSE) | PIECE LEFT, I | 1, 1, 1, 1, 1 | I in all | J, valid, in all | 6.28 |
| C-T-J32-030-b | no label (LOOSE) | no label (LOOSE) | (1, 1, 1, 1, 1) | (I) | (J) | 2.10 |
| C-T-J32-025-a | no label (LOOSE) | no label (LOOSE) | (1, 1, 1, 1, 1) | (I) | (J) | 6.29 |
| C-T-J32-025-b | no label (LOOSE) | no label (LOOSE) | (1, 1, 1, 1, 1) | (I) | (J) | 2.10 |

| δ | Spacing | Stage S Word | Word With The Continued Rows | Rule |
| --- | --- | --- | --- | --- |
| 0.5 | 0.375 | no label (ε = 0.3: LOOSE) | PIECE LEFT, I | both sizes PIECE LEFT with the same class (T-J50-0375-a of stage S, unchanged, and C-T-J50-0375-b) |
| 0.32 | 0.3 | no label (both sizes LOOSE) | no label | ε = 0.3 reads no label (LOOSE) |
| 0.32 | 0.25 | no label (both sizes LOOSE) | no label | both sizes read no label (LOOSE) |

**The word at δ = 0.5: PIECE LEFT, I** (the spacing 0.5 of stage S, unchanged, and 0.375 continued agree), against no label in stage S. **The word at δ = 0.32: no label**, as in stage S. Both are not blind (S40.10): they say that the stopped ends, continued under a rule chosen after seeing them, reached the gate with the reads they printed (at δ = 0.5), or did not (at δ = 0.32, three of four tilted rows). Beside the word at δ = 0.5, unscored, as part E's amendment ruled (E.16): "A split of J is expected" (the author, 2026-11-29); it names no row, time or separation. The scores of S.15 stay as stage S made them, by its letter. **The margins.** C-T-J50-0375-b reached $8.5 \times 10^{-7}$ by the gradient test of its restart (6 iterations), a twelfth of the bar. C-T-J32-030-a reached $7.2 \times 10^{-6}$, 28 percent under the bar, at the stop of its second restart: 2 iterations ending at an abnormal line search; its first restart (128 iterations) had stopped at $1.86 \times 10^{-5}$. Its sibling at ε = 0.3 is the same state ($U$ equal to $5.5 \times 10^{-12}$ relative) and ended LOOSE at $1.87 \times 10^{-5}$.

### S40.27 The read for stage X at these spacings

| δ | Spacing | Stage S Read | Read With The Continued Rows | $(U_T - U_R) / U_R$, ε = 0.1 And 0.3 |
| --- | --- | --- | --- | --- |
| 0.5 | 0.375 | not read (LOOSE) | YES | $-0.168571$, $-0.168571$ |
| 0.32 | 0.3 | not read (LOOSE) | not read (the row at ε = 0.3 and the twin LOOSE) | ($-0.060819$, $-0.060819$) |
| 0.32 | 0.25 | not read (LOOSE) | not read (both rows and the twin LOOSE) | ($-0.060921$, $-0.060921$) |

Values in parentheses involve an end that is not CONVERGED and are prints only.

### S40.28 The expectation of the optional part

| # | Expectation | Confidence | Outcome | Score |
| --- | --- | --- | --- | --- |
| EX17 | (optional part) all seven continued rows end CONVERGED | 50 percent | two CONVERGED, five LOOSE | contradicted |

### S40.29 Deviations of the optional part

One reading: S40.10 names the test of S40.2 for the continued twins at δ = 0.32, whose bar S40.2 writes for δ = 0.4 (0.0060, a tenth of the seed's defect there); at δ = 0.32 the bar was taken as one tenth of $e_{\mathrm{sym}}$ of the seed at ε = 0.1 of each spacing (0.00684 and 0.00683). The twins' defects ($2.6 \times 10^{-6}$ and $7.4 \times 10^{-6}$) pass either bar. The stored twin at δ = 0.5 was given the same test as a print. No row of this part was relaunched; the deviations of S40.20 that concern the shared code (items 6 and 7) apply.

### S40.30 What this part does not show

The part is not blind (S40.10). Its words say that the stopped ends, continued under a rule written after they were seen, reach the gate with the reads they printed, or do not; they do not say that a relaxation designed before the run reaches them. Five of the seven continuations ended above the gate at an abnormal line search or a restart that made no iteration, with $U$ unchanged to $2.2 \times 10^{-11}$ of its value: those ends give no word, and what is printed of them is not a word. The limits of S.1, S.17 and S40.1 stand.

## FINDINGS OF S40.13: THE PRINT OF THE BOX (2026-12-01)

> What the record holds. Control BX was met at its second try, on the text corrected before the amendment's commit (its first try, on the first text, was not met in its distances part). The four new rows ended: both twins CONVERGED (half-widths 9 and 18), both tilted rows LOOSE (T-J40-030-a-H09 with gate $1.37 \times 10^{-5}$ after two restarts, T-J40-030-a-H18 with $1.54 \times 10^{-5}$ after one), none flagged RESTART MOVED. On every tilted end each plane of the reading holds one I piece, the whole J; the piece-to-core distance $d_H$ is 4.205 (half-box 9, LOOSE end: a print), 4.959 (12, CONVERGED) and 6.323 (18, LOOSE end: a print). The prints of the LOOSE ends enter no reading. **The reading is not read** (T-J40-030-a-H09 and T-J40-030-a-H18 ended LOOSE; also $q_H$ differs by 0.469 between the boxes, above the bar of 0.3). EX18 and EX19 are contradicted.

All numbers below are read from [`m5_63_s40_box_summary.json`](../data/m5_63_s40_box_summary.json), written by `m5_63_s40_box_report.py` from the end files of the four rows, the ends of T-J40-030-a and of its reference twin R-J40-030 in S40.2 (the half-box 12, not rerun; the six-component twin was the reference there, so the energy print of that box compares one step), and the record of control BX. The half-boxes, the bars of the readings, the flag FACE-NEAR and the rule for a cluster at a face are the plan's, not the author's. Nothing of S40.13 changes a word of S40.14 to S40.30.

### S40.31 Control BX

Control BX ran under `--selftest` of [`m5_63_s40_box_reads.py`](../scripts/m5_63_s40_box_reads.py) on its constructions (δ = 0.4, spacing 0.3, half-widths 9, 12 and 18, K blend 0.85, I blend 1.25), before any row of S40.13. **Try 1** ran on the first text, before the amendment was public: its distances part was not met (at $s = H - 1$ no piece in any box: the I cluster's circles of radius 0.75 and 1.0 lie inside its core, least gap 0.121 and 0.188 against 0.2, and the circle of 1.5 leaves the grid), and the failing input of its window part did not fail at half-width 18 (the candidate radius, not the face margin, sets the edge there). The text was corrected before its commit (the paragraph "Corrected before its commit" of S40.13). **Try 2** ran on the corrected text, the script changed only to fold it:

| Part | Result | Tries | Deciding Numbers | Failing Input, As Run |
| --- | --- | --- | --- | --- |
| Distances | met | 2 | for $s$ = 2.0 to $H - 1.5$ in steps of 0.5: $d = s + 1.5$, $a = s$, $f = H - s$ within 0.0024 in all three boxes; at $s = H - 1$: no piece, one cluster at a face with $a$ = 7.9976, 10.9976, 16.9976 ($f$ = 1.0024) | $d$ from the box axis: off by 1.5 (4.0024 against 5.5 at $s$ = 4, half-width 9) |
| The planes and $d_H$ | met | 2 (met at 1) | $d_H$ 4.7457, 4.7485, 4.7457 against 4.7464, 4.7501, 4.7464 (planes $0, \pm 1.5, \pm 3.0$; $0, \pm 2.1, \pm 3.9$; $0, \pm 3.0, \pm 6.0$) | the plane $x = 0$ alone: 4.9976 |
| The energy | met | 2 (met at 1) | middle-half energy per length of the untilted seed 2.51098, 2.53809, 2.57631 against 2.5110, 2.5381, 2.5763 (relative $-9.2 \times 10^{-6}$, $-3.1 \times 10^{-6}$, $3.0 \times 10^{-6}$); $e_{\mathrm{sym}}$ of the tilted seed 0.0603 in all three boxes | divided by $2H$: half |
| The window | met | 2 (met at 1) | PIECE LEFT, I for $s$ = 2.5 to 6.0 (9), 2.5 to 9.0 (12), 2.5 to 9.5 (18), no label at every other $s$ from 1.0 to $H - 1.5$ | no face margin: PIECE LEFT, I at $s$ = 6.5 (9) and 9.5 (12); the candidate radius removed: PIECE LEFT, I at $s$ = 10.0 (18) |

One reading: "within about 1.5 of a lateral face" was coded as a cluster with no class, not enclosed, whose centroid lies within 2.0 of a lateral face (S40.37, item 1).

### S40.32 The rows and how they ended

Each new row ran as the rows T of S40.2 (S40.3, six components), from `row_seed` on its own grid: the tilt's factor along $x$ stretches with the box, its width 5 across the line is fixed, and $e_{\mathrm{sym}}$ of the tilted seed is 0.0603 in all three boxes.

| Row | Half-Width ($N$) | From | End | Gate | Iterations | Restarts (Iterations Each) | $U$ End | $e_{\mathrm{sym}}$ End |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T-J40-030-a-H09 | 9 (61) | S40.13 | LOOSE | $1.37 \times 10^{-5}$ | 2463 | 2 (1, 0) | 9.386580376 | 0.5054 |
| R-J40-030-H09 | 9 (61) | S40.13 | CONVERGED | $8.61 \times 10^{-6}$ | 825 | 0 | 10.052567258 | $8.62 \times 10^{-7}$ |
| T-J40-030-a | 12 (81) | S40.2 | CONVERGED | $9.94 \times 10^{-6}$ | 3238 | 1 (6) | 11.845743344 | 0.5427 |
| R-J40-030 | 12 (81) | S40.2 | CONVERGED | $2.73 \times 10^{-6}$ | 931 | 0 | 13.256288214 | $2.95 \times 10^{-6}$ |
| T-J40-030-a-H18 | 18 (121) | S40.13 | LOOSE | $1.54 \times 10^{-5}$ | 4579 | 1 (0) | 16.927499140 | 0.5637 |
| R-J40-030-H18 | 18 (121) | S40.13 | CONVERGED | $9.37 \times 10^{-6}$ | 1033 | 0 | 20.062537049 | $7.16 \times 10^{-6}$ |

No row was cut, capped or relaunched, and none was flagged RESTART MOVED. Each twin passes the test of S40.2 (zero pieces, $e_{\mathrm{sym}}$ at most 0.0060), so the energy of every box is printed; $r_c$ of the twins by (l): 0.4818 (9), 0.4831 (12), 0.4836 (18).

![S40.13: the tilted row (top) and its twin (bottom) in the half-boxes 9, 12 and 18, plane x = 0, the seed at half-width 18 (the start), and d against x / H](../plots/m5_63_s40_box_cross.png)

### S40.33 The distances

Per plane of the reading, the piece's distance $d$ from the core cluster's centroid, its distance $f$ from the nearest lateral face, and the core cluster's distance from the axis; their means $d_H$, $f_H$, $q_H$. A plateau is $d$ within 0.3 of $d_H$ on every plane of the reading.

| Half-Width | Planes Of The Reading | $d$ | $f$ | Core From The Axis | $d_H$ | $f_H$ | $q_H$ | Plateau |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 9 (LOOSE, a print) | 0, 1.5, -1.5, 3, -3 | 4.322, 4.262, 4.262, 4.090, 4.090 | 4.951, 4.997, 4.997, 5.127, 5.127 | 0.273, 0.259, 0.259, 0.217, 0.217 | 4.205 | 5.040 | 0.245 | yes |
| 12 (CONVERGED) | 0, 2.1, -2.1, 3.9, -3.9 | 5.095, 5.011, 5.011, 4.838, 4.838 | 7.359, 7.422, 7.422, 7.558, 7.558 | 0.453, 0.433, 0.433, 0.397, 0.397 | 4.959 | 7.464 | 0.423 | yes |
| 18 (LOOSE, a print) | 0, 3, -3, 6, -6 | 6.518, 6.417, 6.417, 6.132, 6.132 | 12.237, 12.314, 12.314, 12.544, 12.544 | 0.755, 0.731, 0.731, 0.677, 0.677 | 6.323 | 12.391 | 0.714 | yes |

**The bow** (print; $d$ on the planes of the reading and at $k = 3, 4, 5$, the side $x \ge 0$, the other side alike; the clusters with no class were read from the end fields at the fold of the checks, S40.37, item 4):

| Half-Width | $x$: $d$ |
| --- | --- |
| 9 (LOOSE, a print) | 0: 4.322; 1.5: 4.262; 3: 4.090; 4.5: 3.802; 6: no piece, one cluster with no class (47 nodes, $d$ 3.305, $f$ 5.79); 7.5: no piece, one cluster with no class (141 nodes, $d$ 1.932, $f$ 7.09) |
| 12 (CONVERGED) | 0: 5.095; 2.1: 5.011; 3.9: 4.838; 6: 4.432; 8.1: 3.785; 9.9: no piece, one cluster with no class (59 nodes, $d$ 2.900, $f$ 9.16) |
| 18 (LOOSE, a print) | 0: 6.518; 3: 6.417; 6: 6.132; 9: 5.590; 12: 4.769; 15: no piece, one cluster with no class (45 nodes, $d$ 3.501, $f$ 14.63) |

The ends whose distances are printed above include ends that are not CONVERGED (T-J40-030-a-H09 and T-J40-030-a-H18, LOOSE): their distances are printed with their end word beside, and they enter no reading. FACE-NEAR (a piece within 2.0 of a lateral face in any box): not raised (the least $f$ of a piece is 4.95, at half-width 9). No plane of the reading holds a cluster at a face.

### S40.34 The energy

$U_T - U_R$ in each box; per unit length on the middle half $\lvert x \rvert \le H/2$ (comparable across boxes) and on the slab $\lvert x \rvert \le 6$ (comparable with stage S at half-width 12 only). Values in parentheses involve an end that is not CONVERGED and are prints only.

| Half-Width | $U_T - U_R$ | Per Length, Middle Half | Per Length, Slab $\lvert x \rvert \le 6$ | Ends |
| --- | --- | --- | --- | --- |
| 9 | (-0.665987) | (-0.075008) | (-0.069787) | print only (an end not CONVERGED) |
| 12 | -1.410545 | -0.100753 | -0.100753 | both CONVERGED |
| 18 | (-3.135038) | (-0.128979) | (-0.130509) | print only (an end not CONVERGED) |

### S40.35 The readings and the by-products

**The reading: not read** (T-J40-030-a-H09 and T-J40-030-a-H18 ended LOOSE; also $q_H$ differs by 0.469 between the boxes, above the bar of 0.3). The readings need both rows of every box CONVERGED, no RESTART MOVED, exactly one piece in every plane of the reading in every box, and $q_H$ agreeing within 0.3 between the boxes. The two tilted rows of the new boxes ended LOOSE, and $q_H$ reads 0.245, 0.423 and 0.714 (half-widths 9, 12, 18). No reading is evaluated, and no case of the rule of S40.13 is named for these prints. FACE-SET's clause on a plane at 9 without a piece does not arise: every plane of the reading holds one piece in every box.

**Reader (k) beside** (its five planes, the window each box measured: 2.5 to 6.0, 9.0, 9.5): in every box and every plane one piece, class I, inside that box's window, and the whole J, valid. No word: RES is not read in the new boxes.

**By-products** (decide nothing). $U$ at the stops of S40.3 for each row is in the summary; $d$ at a stop is not stored by S40.3 (S40.37, item 3), so $U$ against $d$ has one point per row, its end. The middle-half energy difference per length against $d_H$ over the three boxes: $(d_H, \Delta)$ = (4.205, $-0.07501$) at 9, a print only (the tilted end LOOSE); (4.959, $-0.10075$) at 12; (6.323, $-0.12898$) at 18, a print only (the tilted end LOOSE). Each point lies in its own box.

### S40.36 The expectations

| # | Expectation | Confidence | Outcome | Score |
| --- | --- | --- | --- | --- |
| EX18 | the reading is UNCHANGED | 45 percent | not read | contradicted |
| EX19 | both tilted rows in the new boxes end CONVERGED | 55 percent | both LOOSE | contradicted |

### S40.37 Deviations of S40.13

1. "A cluster within about 1.5 of a lateral face" was coded as a cluster with no class (NOT READ on its circles), not enclosed, whose centroid lies within 2.0 of a lateral face; such a cluster is printed as at a face. The constructions of BX put it at 1.0 from the face. No cluster at a face occurred on any end.
2. BX try 1 ran on the first text of the amendment, before it was public, and its distances part was not met (S40.31); the text was corrected before its commit by the drafter (the paragraph "Corrected before its commit"), and the script changed between the tries only to fold the corrected text. The record of try 1 is kept.
3. The by-product "$U$ against $d$ at the stops": S40.3 keeps at each stop the core cluster's centroid, the pieces per plane and their classes, not the piece's centroid, and keeps the field of the last stop only. $U$ is printed at every stop and $d$ at the end only.
4. The planes of the bow at $k = \pm 5$ in every box, and at $\pm 4$ in the half-box 9, hold no piece: each holds one cluster other than the core with no class on its circles, far from the faces (at half-width 9: 47 nodes, $d$ 3.305, at $x = 6.0$; 141 nodes, $d$ 1.932, at 7.5; at 12: 59 nodes, $d$ 2.900, at 9.9; at 18: 45 nodes, $d$ 3.501, at 15). These clusters were read at the fold of the checks from the end fields by a local script (`smoke/bow_clusters_fold.py` of the run folder), with the readers unchanged; they are printed as found and decide nothing.
5. The rows of S40.13 started together at the amendment's go, while the two rows T at spacing 0.25 of S40.2 still ran; the launcher lent idle slots inside the shared ceiling of twelve, as in S40.9.
6. Edits of `m5_63_s40_box_report.py`. It was written before any row of S40.13 ran, and folded for the corrected text (the cluster at a face, CLUSTER AT A FACE) before any row ran. It was edited once while the rows ran: the label of an end not yet written ("NOT RUN" to "NOT ENDED"), after both rows at half-width 9 had ended and before the report first read them (their end words and gates had been seen in their logs). At the fold of the checks, after every end had been read, its plotting code was edited so that the panel of $d$ against $x / H$ draws the LOOSE ends dashed and open, labeled "LOOSE end, a print". No read, reading or number depends on either edit; the summary regenerated after the fold is byte-identical to the one before it.

### S40.38 What S40.13 does not show

One spacing, one tilt size, one δ. The end faces pin the bowed piece in every box, so a distance that follows the box does not tell the end faces from the lateral ones. No distance was held fixed: the energy at a held distance, which the author's other option asks for, needs a hold that no script of this task has, and is not computed; the energy against $d_H$ over the three boxes compares three boxes, each point in its own box. No continuum limit; nothing at δ = 0.32 or 0.5.

### S40.39 Equation-to-code map and the local arrays of S40.13

| Term | Function | File |
| --- | --- | --- |
| The rows in the half-boxes 9 and 18 (the seed of `row_seed` on the box's grid; the continuation of S40.3, unchanged) | `build_rows`, `do_row` | [`m5_63_s40_box_run.py`](../scripts/m5_63_s40_box_run.py) |
| The planes of the reading and of the bow (nearest $x = kH/6$, by index without repeats) | `plane_idx` | [`m5_63_s40_box_reads.py`](../scripts/m5_63_s40_box_reads.py) |
| The piece without a candidate radius; the cluster at a face | `pieces_no_radius`, `plane_print` | [`m5_63_s40_box_reads.py`](../scripts/m5_63_s40_box_reads.py) |
| $d = \lVert c_{\mathrm{piece}} - c_{\mathrm{core}} \rVert$, $a = \lVert c \rVert$, $f = H - \max(\lvert c_y \rvert, \lvert c_z \rvert)$; $d_H$, $f_H$, $q_H$; the plateau | `plane_print`, `box_prints` | [`m5_63_s40_box_reads.py`](../scripts/m5_63_s40_box_reads.py) |
| The energy per length on the middle half (trapezoid over $\lvert x \rvert \le H/2$, divided by $H$) and on the slab $\lvert x \rvert \le 6$ | `energy_mid` | [`m5_63_s40_box_reads.py`](../scripts/m5_63_s40_box_reads.py) |
| Reader (k) beside, with the window each box measured | `beside_k`, `WINDOW_BOX` | [`m5_63_s40_box_reads.py`](../scripts/m5_63_s40_box_reads.py) |
| Control BX | `bx_distances`, `bx_planes`, `bx_energy`, `bx_window` | [`m5_63_s40_box_reads.py`](../scripts/m5_63_s40_box_reads.py) |
| The readings, CLUSTER AT A FACE, FACE-NEAR, the energy prints and their conditions | `readings`, `main` | [`m5_63_s40_box_report.py`](../scripts/m5_63_s40_box_report.py) |

| Array | Command (from the repository root, `R = openwave/xperiments/m5_liquid_crystal/research`) |
| --- | --- |
| `checkpoints/m5_63/s40/box/rows/<row>/end.npz`, `stop.npz` and `<row>.end.json`, for each of the four rows | `python -I R/scripts/m5_63_s40_box_run.py --row <row> --deadline <epoch>` |
| the control records `checkpoints/m5_63/s40/box/controls/bx_try1.json` (the first text) and `bx_try2.json` | `python -I R/scripts/m5_63_s40_box_reads.py --selftest --out <file>` (try 1 needs the script as it stood then, kept beside the record) |
| the summary and the plot | `python -I R/scripts/m5_63_s40_box_report.py` |

## TASK REVIEW OF STAGE S AT δ = 0.4 (2026-12-01)

**Task Duration:** 03:44 (from the go, 2026-12-01 09:52 EST, to the review, 13:36 EST)
**Usage Cap Triggered:** NO

**Results.** ✅ Every control of S40.5 was met at the first try; control BX of the amendment was met at its second try, on the text corrected before its commit. ✅ RES is met at δ = 0.4 at both spacings: the K-like core of the reference twin reads $r_c$ = 0.483 and 0.482, 1.61 and 1.93 spacings. ⚠️ Of the twelve rows, seven ended CONVERGED and five LOOSE after their restarts. ✅ T-J40-030-a reads PIECE LEFT, I (one I piece 5.01 to 5.10 from a K-like core that sits 0.43 to 0.45 from the axis, the whole J, in all five planes), on a gate 0.6 percent under the bar. ⚠️ The three other tilted rows read no label (LOOSE), so **the word at δ = 0.4 is no label**. 🔶 The optional part, not blind: two of the seven continued rows reached the gate; the word at δ = 0.5 becomes PIECE LEFT, I and the read for stage X at (0.5, 0.375) becomes YES; the word at δ = 0.32 stays no label. ⚠️ The print of the box: both tilted rows in the new half-boxes ended LOOSE, and the core's distance from the axis differs by 0.469 between the boxes, so **the reading is not read**; the distances $d_H$ = 4.205, 4.959 and 6.323 (half-boxes 9, 12, 18) are prints, two of them from LOOSE ends. Expectations: EX12 and EX15 borne out; EX13, EX14, EX16, EX17, EX18 and EX19 contradicted. The author's sentence "A split of J is expected" stays beside the words, unscored.

**Issues / blockers.** (1) The end rule binds, not the reads. The rows that give no word stopped where the optimizer no longer lowered $U$: on the rows at δ = 0.4 and the continued rows the restarts moved $U$ by at most $2.2 \times 10^{-11}$ of its value, the gates miss the bar by factors of 1.004 to 4.4, and at δ = 0.4 the two tilt sizes of each pair reached the same $U$ to $1.4 \times 10^{-11}$ relative. The continuation of S40.3 turned four rows into CONVERGED ones (two at δ = 0.4, two continued) and left twelve above the gate (five at δ = 0.4, five continued, two of the box). A later plan needs an end rule that such a stop can meet or fail on stated grounds, fixed before its rows. (2) The first text of S40.13 could not be met by its own control (the distances part at one point of its range); it was corrected before its commit and the first try is on record (S40.31). (3) Two script edits made after a row had ended (plotting code and a label) were found by the audit and are listed (S40.20, S40.37); no read, word or number depends on them.

**Checks.** A numbers check recomputed the 23 stored ends and every table number with its own code and its own readers: no mismatch above a wording level. An adversarial audit re-derived every end word, the row word, the reference twins, RES, the read for stage X, the box prints and each score: no blocker; one major (reads of LOOSE ends stated in two leads and one table without being marked as prints) and the minors of both checks were folded into S40.14 to S40.39 with no word, score or number changed.

**Deviations from plan.** The thirteen items of S40.20, the one reading of S40.29 and the six items of S40.37. The repo owner approved this review with the deviations as listed there.

**Action needed.** One results post to the author on discussion #186 once the part of [M5.62](m5_62_task_details.md) that still runs has closed (the [thread record](m5_32_convo.md) holds its row). The next draft of stage X takes δ = 0.4, the author's answers of 2026-12-01, the untilted symmetric J structure from the reference twins (S40.18) and an end rule for stops at which $U$ no longer decreases; it needs its own audit and its own go.

**Scope.** One lattice action with toy parameters, static states, held faces, half-box 12 (9 and 18 for one pair), one tilt form at two sizes, δ = 0.4 at two spacings, and the continued ends at δ = 0.5 and 0.32. The record supports: the cores are resolved at δ = 0.4 at both spacings; one tilted row at δ = 0.4 relaxed to a state with one I line off the axis and a K-like core; at δ = 0.5 both spacings read the same, one of them not blind. It supports no statement on the word at δ = 0.4 or 0.32, on whether the piece's distance is set by the box, on a bound pair against a pair pushed apart, on the stability of the symmetric state, on a continuum limit, or on any dynamics.

**Model documents.** The model briefing, the canonical registry and the scorecard state nothing this review changes.

**Findings.** At δ = 0.4 the cores are resolved and one converged tilted row shows the J line split into an I line off the axis and a K-like core, but the three other tilted rows stopped just above the gate, so the word at δ = 0.4 is no label. The print of the box gives three distances that grow with the box and no reading, since two of its rows also stopped above the gate.

**Research docs created / updated.** This document (the addition S40.1 to S40.13, the findings S40.14 to S40.39, this review); [`m5_63_s40_seeds.py`](../scripts/m5_63_s40_seeds.py), [`m5_63_s40_reads.py`](../scripts/m5_63_s40_reads.py), [`m5_63_s40_run.py`](../scripts/m5_63_s40_run.py), [`m5_63_s40_report.py`](../scripts/m5_63_s40_report.py), [`m5_63_s40_box_run.py`](../scripts/m5_63_s40_box_run.py), [`m5_63_s40_box_reads.py`](../scripts/m5_63_s40_box_reads.py), [`m5_63_s40_box_report.py`](../scripts/m5_63_s40_box_report.py); [`m5_63_s40_summary.json`](../data/m5_63_s40_summary.json), [`m5_63_s40_cont_summary.json`](../data/m5_63_s40_cont_summary.json), [`m5_63_s40_box_summary.json`](../data/m5_63_s40_box_summary.json); the eight plots `m5_63_s40_*.png`, embedded above; the [roadmap](../m5_roadmap.md) row.
