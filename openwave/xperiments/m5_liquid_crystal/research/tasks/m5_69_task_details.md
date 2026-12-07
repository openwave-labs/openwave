# M5.69: one B = 1 proton with its winding in the compact rotation R and a nonwinding time

> Opened 2026-12-06 from the author's post of that day on discussion #186 ([discussioncomment-20185957](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20185957), 17:42 UTC; [thread record](m5_32_convo.md); archived verbatim in [`../archive/d186/`](../archive/d186/_INDEX.md)). Roadmap row: [M5 roadmap](../m5_roadmap.md).

**Status: a stub with a first sizing.** The author's answer of 2026-12-07 (§ 9) moves the candidate and gives the action of the first rows; §§ 3 to 8 are kept as written on 2026-12-06. No plan was written when this document was opened; nothing ran except one plan-time probe on synthetic fields (§ 5), and nothing runs before a plan, its audit and the user's go. The post releases capstone 5.6 with the record [doi:10.5281/zenodo.23994958](https://doi.org/10.5281/zenodo.23994958), which the volume's cover gives for all versions. Its first volume was read the same day, by text search, at the cover, the abstract, the v1 action and the topology paragraph after it (lines 1230 to 1310 of the text extract), paragraph 32 on the pion variable (line 3710), paragraph 38 on the block projection (line 3928), paragraphs 40, 41 and 45, the candidate action and its term table (Sec. I.0d, after paragraph 45), the reviews of the last release candidates, the kill tests, the change log of 5.6, and an earlier control of the nucleon anchors (line 7681); the second volume was not read. The author's statements and the document's are evidence, not resolution.

## 1. What the post states

| Point | The Author's Words | Bearing On This Task |
| --- | --- | --- |
| Gravity's frame | "Gravity's frame is Lorentzian. The teleparallel term 𝕋(E) leaves free exactly the SO(1,3) rotations; compact time-mixing rotations get full weight (checked numerically). So the frame is 2108's O ∈ SO(1,3), not compact SO(4)." | the frame of the proton's field is $O \in SO(1,3)$; the volume grades the statement S, "checked numerically" |
| Metric and matter | "Metric and matter are separate." A stretch cannot be "both the Planck-stiff metric and 2108's spectrum (g,1,δ,0)"; "The fix is a coframe E = O P_g and the shape M = O D Oᵀ, sharing the frame." | two fields share one frame: the coframe $E$ and the shape $M$ |
| Time | "Time doesn't wind." "B_time = B_t − n_L + n_R = 0"; "Baryon winding lives in the compact rotation R of O = Λ(η)R. The time pin acts on boosts only, now with the right sign b_t(cosh η − 1) ≥ 0." | the seed winds in $R$ and holds the boost $\eta$ trivial; the volume grades the winding statement H, "not replayed" |
| Charge | "Charge = B/2 + I₃", $B/2$ "topological", $I_3$ carried by $\pi^\pm$; the roll "Q/e = Δφ/π" | a read of the end state a plan may add; not a gate of the ask |
| Weak decays | "Per tick of the object's clock, P = (mc²/v)⁴/192π²"; "the test is the coefficient G_F from one action. The W is the effective description of a heavy field state." | none on the proton rows |
| Lepton families | three tetrahedral pairings give a singlet and a doublet under $S_3$; "Only a reflection-odd term splits the doublet"; one phase δ = 2/9 gives both mass ratios, a chiral part "tan(2/9) = 0.23 of the even amplitude" | none on the proton rows |
| Open gates | "1. One 3D proton on the fully specified action, with winding in R and nonwinding time"; "2. The constraint count of 𝕋 + quartic + time pin. A massive local boost means a preferred frame; does that pass α̂₁, α̂₂ and GW170817?"; "3. The anomaly-matched selection rule on" a B = 1 → 0 history | gate 1 is the ask; gate 2 decides whether the time pin may stand as written |
| OpenWave's rows | "for OpenWave's criteria, the rows that changed are gravity's frame (now Lorentzian, γ = β = 1 with GR's frame-dragging sign) and the weak sector (per-tick law, W as a field state)" | a scorecard matter, not this task; no cell is read here |

## 2. The ask

The last sentence of the post, in full: "Is a nonwinding-time / R-winding proton something your solver could also try?"

The author's side runs the same gate (the post listed it as running). The volume states it twice, as evidence:

| Place In The Volume | The Words |
| --- | --- |
| Reviews of rc23, item (k) | "Next: a mass-matched B = 1 state with its full Hessian, gap and off-axis modes included, then one three-dimensional proton on the fully specified action (winding in the compact polar rotation, nonwinding time) that tests stability and the candidate on the same configuration." |
| Kill test 1 (the list reordered in rc14, the proton first) | the proton on one action (positive $f_\pi$, quartic, sextic, pin): classical mass plus "the standing-wave energy of the same action", $938 \pm 100$ MeV at $f_\pi = 92.4$ MeV; the same correction to $\mu_V$, $\mu_S$, $\alpha_E$, $g_A$, $g_{\pi NN}$; and $\Theta \ge 76$ (set in LaTeX from a text extract) |
| The finite action, paragraph 40 (lines 4166 to 4170 of the extract) | restoring the positive quadratic term at $f_\pi = 92.4$ MeV gives a radial minimum, "the lightest sampled one at the registered 0.51 fm radius is 1837.7 MeV (frozen-gap control 1836.3), twice the proton's 938.27"; "the Hessian of a matched proton is open" (graded C) |

The volume does not state the grid, the box, the boundary, what is held or the end rule of the author's own three-dimensional run; "stable" is read from item (k) as a full Hessian "gap and off-axis modes included". The post registers no prediction for this gate.

## 3. The action as the document states it

The candidate as displayed after paragraph 45 (revised in rc14, rc25, rc26 and rc28), signature $(-,+,+,+)$, $L = T - V$. Every equation in this section is as the document writes it, set in LaTeX from a text extract; none was checked on OpenWave.

The display (line 4710 of the extract, with a line of stray glyphs at 4711 under its first terms) prints no parentheses after $\kappa$:

```math
L = -\kappa \lVert [DM, DM]_{\mathrm{bd}} \rVert^2_{G_N} - \lVert \cdot \rVert^2_C - V(\mathrm{spec} \ M) + L_{\mathrm{VMN}}(R; D) - V_\pi(z_\perp) - b_t (\mathrm{tr} \ P_t O - 1) +
L_6 - V_{\mathrm{pin}}(h) + \frac{c^4}{16 \pi G} \mathbb{T}(E) - \frac14 F_{\mu\nu} F^{\mu\nu} + A_\mu J^\mu_{\mathrm{em}}
```

The cover (line 19 of the extract) groups the first two terms under $\kappa$:

```math
L = -\kappa \left( \lVert [DM, DM]_{\mathrm{bd}} \rVert^2_{G} - \lVert \cdot \rVert^2_C \right) - V(\mathrm{spec} \ M) + L_{\mathrm{VMN}}(R) - V_\pi(z_\perp) - b_t (\mathrm{tr} \ P_t O - 1) + L_6 - V_{\mathrm{pin}} + \ldots
```

In the cover's grouping the C channel is subtracted from the quartic, as the text after the display says ("the quartic's abelian area channel" is "subtracted"); in the display as extracted it enters with the opposite sign and without $\kappa$. Which grouping the volume prints cannot be read from the extract (the stray line at 4711 may hold the brackets); this document does not choose, and a plan asks.

```math
\mathbb{T} = \frac14 T_{abc} T^{abc} + \frac12 T_{abc} T^{bac} - T_a T^a, \qquad T_{abc} = \partial_b E_{ac} - \partial_c E_{ab}
```

**The fields.** $E = O P_g$ (the coframe, sixteen components, $P_g \to 1$ in vacuum), $M = O D O^{\mathsf T}$ (the matter shape with the spectrum $D$), $O = \Lambda(\eta) R$ with $R \in SO(3)$ "the little group of t" and $\Lambda(\eta)$ a boost of rapidity $\eta$. The vacuum is $(g, 1, \delta_{\mathrm{vac}}, 0)$ with $\delta_{\mathrm{vac}} \lesssim 10^{-21}$. The charge generator $Q = -c_t + I_3 + B/2$ is "imposed" ($c_t$ is not defined in the passages read).

| Term | As The Document States It | Likelihood, Anchor | Left Open |
| --- | --- | --- | --- |
| quartic | block projection $P_t \partial M P_t + P_s \partial M P_s$, or $D_\mu M = \partial_\mu M - [\Omega_\mu, M]$ with $\Omega = [dP, P]$; contracted with $G_N$ ($= I - 2 P_t$ at the vacuum lapse); "positive for static fields" | 97 %, $\alpha$ | the normalization: $\kappa = \alpha \hbar c / 16 \pi$ against $b = \alpha \hbar c / 8 \pi = 2 \kappa$, "one normalization must be carried through all three" |
| $\lVert \cdot \rVert^2_C$ | the quartic's abelian area channel, subtracted so the connection $A$ counts the Coulomb energy once | (branch B) | its argument is elided in the display |
| $V(\mathrm{spec} \ M)$ | the vacuum, the charge's core by balance with the quartic | 90 %, $m_e$ | its formula is not in the passages read |
| $L_{\mathrm{VMN}}(R; D)$ | "a functional of R alone" (the invariant trace form would give boosts negative gradient energy); written $(R)$ on the cover and $(R; D)$ in the display | 70 %, $f_\pi$, $e$, $c_6$, $m_\pi$ | its formula is not printed in the candidate; an earlier control of the volume carries $f_\pi^2 \lvert \nabla q \rvert^2 / 2$ and $f_\pi^2 m_\pi^2 (1 - q \cdot q_{\mathrm{vac}})$ with $\kappa_q / \hbar = 1 / 2 e^2$ |
| $V_\pi(z_\perp)$ | even in the pion field, $z_\perp = (2 - \mathrm{tr}[(I - 2 P_t) O]) / 4 \in [0, 1]$, equal to $1 - q_0^2$ at $O = \mathrm{diag}(1, R)$ | 70 % (with VMN) | its formula is not printed |
| time pin | $b_t (\mathrm{tr} \ P_t O - 1) = b_t (\cosh \eta - 1) \ge 0$; spatial rotations leave it zero | 40 %, $m_T / g_T = 123$ GeV via $G_F$ | gate 2 of the post (a massive local boost is a preferred frame) |
| $L_6$ | the proton's sextic; in the v1 action $\kappa^2 \sigma_3(\tilde D)$, $\tilde D = D^h + \tfrac12 \partial h \otimes \partial h$ | $c_6$ listed with the VMN anchors | whether $L_6$ acts on $M$'s hard strain or on $R$'s baryon current |
| $V_{\mathrm{pin}}(h)$ | on the nearest top gap $h$; v1 printed $H (1 - h^2)^2$; an inverse-gap pin $\Lambda^4 (h^{-3} - 1)^2$ is "registered" as a proposal | $H$ near the Planck scale | the floor of the inverse-gap pin (lines 4754 to 4756 of the extract) is unreadable and is not reconstructed here |
| $\mathbb{T}(E)$ | "the only two-derivative term of E that leaves the six frame rotations to the quartic"; $\gamma = \beta = 1$ | 85 %, $G$ | whether $b, c$ are frame or coordinate indices and which metric raises them; the universality gate; "no gradient energy of the time line outside cores" |
| $A$, $J_{\mathrm{em}}$ | a U(1) connection coupled to the topological current, $J_{\mathrm{em}} = \tfrac12 J_B + J_{I_3}$ inside a baryon | $\alpha$ | the static potential of two electrons and the radiated power of this one action "are still to be verified" |

The tail of the cover's formula (the gravity coefficient, lines 19 to 21 of the extract) is broken across lines and was read from the display after paragraph 45 instead.

## 4. A note on the spectrum under a boost (made when this document was written; an identity, not run)

For $O \in SO(1,3)$, $O^{\mathsf T} \eta O = \eta$ gives $O^{\mathsf T} \eta = \eta O^{-1}$, so $M \eta = O (D \eta) O^{-1}$: the eigenvalues of $M \eta$ are those of $D \eta$ for every boost, while the plain eigenvalues of $M = O D O^{\mathsf T}$ move with $\eta$. A plan reads "spec M" as the eigenvalues of $M \eta$ (as M5.32 R29 did, with $N = M \eta$) or asks.

## 5. What is on record on OpenWave, and what would be new

| Record | What It Holds | What A Plan Would Reuse |
| --- | --- | --- |
| [M5.64](m5_64_task_details.md), [`m5_64_energy.py`](../scripts/m5_64_energy.py) | a real symmetric 3 × 3 field on a cubic grid of half-width 6, outer shell held at the vacuum; the hard branch with one quaternion per node, $M = R(\hat q) \Lambda R(\hat q)^{\mathsf T}$, and its gradient by the chain rule; the seed $f = \pi (1 - s)^3 (1 + 3 s)$, $q = (\cos f, \sin f \ \hat r)$ | the seed is a winding in $R$; the hard branch is a field of rotations at a frozen spectrum |
| [`m5_64_static.py`](../scripts/m5_64_static.py) | L-BFGS-B under the continuation of M5.63, the end words (SETTLED, CAPPED, CUT and the rest) and the repeat test from a perturbed end | the descent, its end rule and the repeat |
| [`m5_64_reads.py`](../scripts/m5_64_reads.py) | `degree_of`, the degree of a lifted quaternion field (signed tetrahedra, two points that must agree); the energy centroid and radius | the B read of a winding in $R$ |
| [M5.68](m5_68_task_details.md), [`m5_68_lattice.py`](../scripts/m5_68_lattice.py) | `hess_products` and the lowest Hessian values from two starts, with labels | the stability read |
| [M5.32](m5_32_task_details.md) R23, R29 | 4 × 4 fields with $\eta = \mathrm{diag}(-1,1,1,1)$; `torsion_qep` in [`m5_32_r29_0_form.py`](../scripts/m5_32_r29_0_form.py), a quadratic torsion pencil on sixteen components (a dispersion at the form level, not a lattice energy) | the index conventions of a 4 × 4 field |

**What would be new code.** The boost field $\eta$ and the time pin; the 4 × 4 shape with the block projection and $G_N$; the VMN terms on $R$, $V_\pi$ and $L_6$ on a lattice; the coframe $P_g$ with $\mathbb{T}(E)$ as a lattice energy; the connection $A$ with its source; a charge read. None has a class of record on OpenWave.

**A plan-time probe (synthetic fields, arithmetic only).** On a periodic box of $40^3$ nodes with spectral derivatives, one smooth field each (one seed), the integrand $\det E \ \mathbb{T}$ of a static coframe $E = O$ (indices raised with $E^{\mathsf T} \eta E$), integrated over the box, was below $3 \times 10^{-13}$ of the integral of its absolute value for a field of spatial rotations, one of boosts and one of both. An independent check (closed-form group fields, frame indices, $32^3$ nodes, two seeds) gave $3 \times 10^{-13}$ to $4 \times 10^{-9}$ for the same classes. For compact time-mixing rotations the ratio was 0.97 to 0.99 in the two checks; for stretches it ranged from 0.003 to 0.77 with the field drawn, so no single figure stands for that class. The figures depend on the resolution; the contrast between the classes does not. This is the known property of the teleparallel scalar (a local Lorentz rotation changes it by a divergence), and it agrees with the volume's statement at full nonlinear order: at $P_g = 1$ the term $\mathbb{T}(E)$ adds no energy in the bulk, whatever $O$ does.

## 6. What a plan has to settle

1. **The fields on the lattice.** Which move: $R$ (a quaternion per node, as the hard branch of M5.64), $\eta$ (three per node), $D$ (four eigenvalues, or a symmetric matrix: the volume says the split "adds the shape D to the sixteen components of E"), $P_g$ (ten), $A$ (one to four). At the anchors the top gap ($H$ near the Planck scale), the coframe ($c^4 / 16 \pi G$) and the boosts ($m_T / g_T = 123$ GeV) are many orders stiffer than the nucleon's scale; a plan states which it holds at the vacuum as constraints, with the reason, and what the rows then cannot say.
2. **A static functional bounded below.** The volume makes $L_{\mathrm{VMN}}$ a functional of $R$ alone because the invariant form gives boosts negative gradient energy; the block-projected quartic is stated positive for static fields; $\mathbb{T}$ is a divergence at $P_g = 1$ (§ 5). So $\eta$ may carry no gradient energy of its own: only the pointwise pin and its coupling through $M$. A plan shows the static energy is bounded below on the fields it frees, and fixes how a field with no gradient term is held on a lattice (a checkerboard control, as M5.64 fact 6 found for a one-matrix checkerboard).
3. **The seed.** Winding in $R$: the M5.64 hedgehog, centered between nodes. Nonwinding time: $\eta = 0$ at the start. With $O = \mathrm{diag}(1, R)$ the time leg is constant ($B_t = 0$), and the volume states $n_L = n_R$ on the pinned sector, so $B_{\mathrm{time}} = 0$ at the seed; the definitions of $B_t$, $n_L$, $n_R$ beyond the topology paragraph after the v1 action ($\pi_3$ of the vacuum orbit, line 1307 of the extract, partly unreadable) were not found in the volume.
4. **The boundary.** The outer shell held at the vacuum (as M5.64), or free faces; the size of the box against the core in the units of the anchors.
5. **The reads.** B as the degree of $R$ (`degree_of`, integer tolerance as M5.64); the top gap's least value (a proton must not close it); the energy in MeV at the anchors; the charge, if the plan keeps $A$ and $Q$.
6. **What counts as a proton at the end.** A settled B = 1 end whose lowest Hessian values, off the zero modes (three translations and three rotations for a hedgehog, to be counted at plan time), are not negative on two grids; "gap and off-axis modes included" means the Hessian runs on every free field, not on $R$ alone.
7. **The end rule.** The words of M5.64 § 5 (SETTLED, CAPPED, CUT) with their repeat test, or a rule of its own.
8. **Controls with known answers.** The standard B = 1 chiral soliton of the sigma model with the commutator quartic in the currents, whose energy and radial profile are in the literature; a radial one-dimensional solve of the reduced action as a reference for the three-dimensional rows (row C1D of § 7); the probe of § 5 as a check of any lattice $\mathbb{T}$.
9. **Predictions.** The post registers none for this gate. Kill test 1 of the volume states a band for the classical mass plus the standing-wave energy, a quantity outside the candidate rows below; a plan scores nothing against it unless the author registers a read for the classical mass alone.

## 7. A first sizing against the compute budget

**Unit:** a node-evaluation of the energy with its gradient, as in the earlier plans. **Class of record:** the static rows of M5.64 § 12 (L-BFGS-B, cap 10000 iterations at $N \le 96$ and 15000 at 144, a read every 10 iterations): about $1.2 \times \mathrm{cap} \times N^3$ per relaxation, its repeat test at 2000 iterations; a Hessian read as in M5.68 (two starts, 3000 products each, a product two node-evaluations): $1.2 \times 10^4 \ N^3$; a radial one-dimensional solve as the rows R1 of M5.68 (3000 nodes), about $2.2 \times 10^8$ a row.

**Components per node** ($c$): 4 for $R$ alone (a quaternion); 11 with $\eta$ (three) and the four eigenvalues of $D$; 25 with $P_g$ (ten) and $A$ (four) as well; 31 if $D$ is a symmetric matrix (ten) in place of its four eigenvalues. **Memory of a relaxation:** the L-BFGS part of the rule of M5.64 § 12, about $8 \cdot c \cdot N^3 \cdot 46$ bytes (memory 20), without the reader's term of that rule. **Memory of a Hessian read:** the record of the rows HE of M5.64 (amendment 4 § III (9): about 2.5 GB at 48 nodes and 10 GB at 96 per process for six components, about 32 GB at 144 extrapolated), scaled by $c / 6$ and by $(N - 2)^3$.

| Candidate Row | Content | Node-Evaluations At Caps | Memory Per Process |
| --- | --- | --- | --- |
| R0 | $R$ alone (the rest held), the hedgehog seed, $N$ = 48, 72, 96, each with its repeat | $2.0 \times 10^{10}$ | 0.2, 0.6, 1.3 GB ($c$ = 4) |
| R0-144 | the same at $N$ = 144 | $6.1 \times 10^{10}$ | 4.4 GB |
| R1 | $R$, $\eta$ and $D$'s eigenvalues free, from the same seed, $N$ = 72, 96, with repeats | $1.8 \times 10^{10}$ | 1.5, 3.6 GB ($c$ = 11) |
| R1-144 | the same at $N$ = 144 | $6.1 \times 10^{10}$ | 12.1 GB |
| H | the Hessian read on the ends of R1 at 72 and 96 | $1.5 \times 10^{10}$ | about 7.6 and 18 GB |
| H-144 | the same on the end of R1-144 | $3.6 \times 10^{10}$ | about 59 GB |
| C | the chiral-soliton control at $N$ = 72, a relaxation and its Hessian | $9.0 \times 10^9$ | 0.6 GB, its Hessian about 2.8 GB |
| C1D | radial one-dimensional solves of the reduced action and of the chiral soliton, two rows | $4.4 \times 10^8$ | small |
| MS | a mass-matching scan, 10 values of one anchor at $N$ = 96 | $1.1 \times 10^{11}$ | 1.3 to 3.6 GB |
| X192 | R1 at $N$ = 192 with its repeat and its Hessian | $2.3 \times 10^{11}$ | 28.7 GB the relaxation ($c$ = 11), about 140 GB its Hessian |
| PG | $P_g$ free with $\mathbb{T}(E)$ at the anchor $G$ | not sized | the coframe's stiffness against the nucleon's is far below float64 resolution: not a compute question |
| SW | the standing-wave energy of kill test 1 on the three-dimensional state | not sized | no method on record on OpenWave |

At $c$ = 25 (the coframe and the connection free) every relaxation's memory is $25 / 11$ of the column (8.1 GB at 96, 27.5 GB at 144, 65.1 GB at 192), and at $c$ = 31 it is $31 / 11$ of it.

**Totals in the unit.** R0, R1, H, C and C1D: $6.2 \times 10^{10}$. With the rows at 144: $2.2 \times 10^{11}$. With MS as well: $3.3 \times 10^{11}$. With X192 as well: $5.6 \times 10^{11}$. The sizes of record of one go: the go of [M5.68](m5_68_task_details.md) at its caps, about $4.6 \times 10^{11}$ (amendment 1 § VII), and the path set of [M5.64](m5_64_path_stage.md) in amendment 6, $6.9 \times 10^{11}$ without and $1.08 \times 10^{12}$ with its conditional last row.

**Memory against the records of earlier goes.** The ceiling of a go is a parameter fixed at the go. The figures of record per process: M5.68 at most about 1.0 GB (amendment 1 § VII); the rows HE of M5.64 about 10 GB at 96 (30 GB for the three; amendment 4 § III (9)) and about 32 GB extrapolated at 144, a row amendment 4 left out; a path row of M5.64 at 96 about 15 GB with 24 images and 23 GB with 84 images held, and at 144 about 42 GB with every read at once, its reads limited by the ceiling (amendment 6 § V).

**What the size does not hold.** The work per node of every new term (§ 5) has no class of record, and the work per node of R1 (a 4 × 4 shape with the block projection, the boost and the VMN terms) is not that of the hard branch of M5.64; only a timing unit in the plan prices them, and it could move every row. The caps are those of M5.64's class; an action with stiffness ratios set by its anchors may reach them more often.

**Of the order of one go, by count:** R0, R1, H, C and C1D (about a seventh of the go of M5.68 in node-evaluations), and the set with R0-144, R1-144 and MS. **Conditional:** H-144 (about 59 GB per process) and X192 ($2.3 \times 10^{11}$, half of the go of M5.68 by count; 28.7 GB for its relaxation and about 140 GB for its Hessian): inside one go by count, they run only if the plan's memory ceiling holds them and its timing unit prices them inside the cap. **Beyond one go or outside the budget:** SW (unsized, with no method on record) and PG (not a compute question at the anchors). If a plan keeps either, it is named for the roadmap's COMPUTE HELP WANTED table, as [M5.67](m5_67_task_details.md) was.

## 8. Not computed, not known, and questions a plan would put to the author

**Not computed.** Any relaxation, Hessian or timing of any row; the radial reduction of the action; the bound below of the static functional on the freed fields; the anchors in lattice units; the zero-mode count; the second volume.

**Not known.** The formulas of $L_{\mathrm{VMN}}$, $V_\pi$, $V(\mathrm{spec} \ M)$ and the form of $L_6$ as the candidate uses them; the normalization of $\kappa$; the grouping of the quartic and the C channel (§ 3); the symbol $c_t$; the author's grid, box and end rule; how the anchor $123$ GeV maps to $b_t$ on a lattice.

| Question | Default A Plan Would Take |
| --- | --- |
| Which fields move in the first rows, and which are held at the vacuum | R0 then R1 of § 7: $R$ alone, then $R$ with $\eta$ and the eigenvalues of $D$; $P_g = 1$ and $A = 0$ throughout |
| The formulas of $L_{\mathrm{VMN}}(R; D)$, $V_\pi$, $L_6$ and $V(\mathrm{spec} \ M)$, with the anchors in one set of units | the plan waits for the author's formulas; without them it runs the control C alone |
| What "stable" means for the gate | no negative Hessian value off the zero modes on two grids, on every free field |
| Whether a read of the classical mass alone, against a number the author registers before any run, is wanted | no score; the mass is printed |

## 9. The author's answer of 2026-12-07: the candidate moved, and the action of the first rows

The author answered the results post of [M5.68](m5_68_task_details.md), which carried the questions of § 8, on 2026-12-07 at 05:54 UTC ([discussioncomment-20197230](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20197230); [thread record](m5_32_convo.md); archived verbatim in [`../archive/d186/`](../archive/d186/_INDEX.md)). Every equation and number in this section is as the post writes it, set in LaTeX; none was checked on OpenWave (evidence, not resolution). The post names a release candidate of capstone 5.7 as carrying what changed since 5.6; that volume was not read when this section was written.

**What moved.** "Since 5.6 the candidate has moved. The baryon now winds the spatial frame (the \"diagonal sector\", O = diag(1, Ad q)), the time line is fixed, and the time pin is inactive there. So M5.69 does not need the boost field, the coframe, the teleparallel term or the pin. It needs only the matter action" that two runs of the author's side used that day, "calibration D".

**The energy density, in one set of units:**

```math
e = \frac{A}{2} \ \sigma_1(D_h) + \frac{A \kappa}{2} \ \sigma_2(D_h) + c_3 \ \sigma_3(\tilde D) + \frac{A}{2} \ \lvert \nabla h \rvert^2 + D_\pi \ h^4 \ (1 - q_0^2) + V_{\mathrm{pin}}(h)
```

```math
q \in S^3, \qquad (D_h)_{ij} = 2 h^2 \ \partial_i q \cdot \partial_j q, \qquad \tilde D = D_h + \tfrac12 \ \partial_i h \ \partial_j h, \qquad A = \frac{f_\pi^2}{2 \hbar c}, \qquad c_3 = \frac{A \kappa^2}{2}, \qquad D_\pi = A \left( \frac{m_\pi}{\hbar c} \right)^2
```

with $\sigma_1$, $\sigma_2$, $\sigma_3$ "the elementary symmetric functions of the 3×3 strain", and the constants $f_\pi$ = 92.3 MeV, $m_\pi$ = 138 MeV, $\kappa$ = 0.0731 fm². On that $\kappa$: "This κ is the dimensional quartic coefficient. It is **not** the electron-sector κ = αħc/16π of the capstone; the two symbols collide, and we will rename one." For the first rows: "freeze the gap (h = 1)".

**Reference values**, from a three-dimensional run on $45^3$ nodes and an independent radial solver, both of the author's side:

| Quantity | Three-Dimensional Run | Radial Solver |
| --- | --- | --- |
| classical energy | 1450.9 MeV | 1450.93 MeV |
| with the rigid rotor | 1524.3 MeV | 1524.2 MeV |
| the Δ to N splitting | 293.6 MeV | 292.9 MeV |
| baryon rms radius | 0.525 fm | 0.525 fm |

**The gate.** "\"Stable\" for the gate means no negative mode of the full static Hessian beyond the three translations and three isorotations, with the gap included when it is released."

**A released gap.** "If you then release the gap, the wall is K(h⁻⁶ − 1)²/4, with K fixed by a gap mass m_h through V''(1) = A m_h²." By the author's radial runs the nucleon of this calibration survives only for a gap mass above about 20 to 50 GeV (a Δ to N splitting of 332 MeV at 20 GeV and 299 MeV at 50 GeV). The second derivative of that wall at $h = 1$ is $18 K$ (arithmetic made when this section was written), so the rule reads $K = A m_h^2 / 18$ with $m_h$ as an inverse length.

**The divergence of § 5.** "Your check that 𝕋 integrates to a divergence with the metric frozen is what we expect. The teleparallel scalar equals −R plus a total divergence, and R = 0 for a flat metric. So it adds no bulk energy to a static proton."

**What this changes in §§ 3 to 8.**

| Section | Change |
| --- | --- |
| § 3, the action | the first rows run the energy density above, not the candidate of capstone 5.6; the boost, the coframe, the teleparallel term, the time pin and the connection are not fields of these rows; the grouping of the quartic and the C channel is not needed for them |
| § 6, points 1 to 3 | one field moves, a unit quaternion per node (the hard branch of M5.64 and its seed), with the gap frozen; a later row frees the gap $h$ |
| § 6, point 6 and § 8 | "stable" is the author's definition above: six zero modes, the gap included when it is released |
| § 6, point 8 | the reference values above are the known answers of the author's side; a control of OpenWave's own (a radial solve of this energy) still precedes the three-dimensional rows |
| § 7, the sizing | the first rows are of the class R0 (four components per node), a gap-released row has five; R1, PG and the rows with $\eta$ are not asked. The work per node of $\sigma_2$ and $\sigma_3$ on a lattice has no class of record, so a timing unit still prices every row |
| § 8, not known | the formulas of the matter terms are given for this calibration; $V_{\mathrm{pin}}$ is a constant at a frozen gap |

**Not stated in the post, for a plan to settle or ask:** the box, the spacing and the boundary of the run on $45^3$ nodes and its end rule; the lattice form of the strain and of $\sigma_2$, $\sigma_3$ (which differences); how the rigid rotor's energy and the Δ to N splitting are read from a static end (the moment of inertia and its formula); whether a read of the classical energy against 1450.9 MeV is registered as a prediction or stays a comparison; what the name "calibration D" covers. Nothing was computed for this section.

**Order.** The author put this task second: "M5.64 first, then M5.69, then M5.70."
