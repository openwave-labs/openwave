# M5.64, the path stage: amendments 4 to 7 of the plan

> A part of the record of [M5.64](m5_64_task_details.md), the gap-closing barrier of a B = 1 texture on the real frame. The plan, amendments 1 to 3 and the records of stages S and S2 are in the task document; section, equation, fact and control numbers that name no file refer to it. Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md).

**Why a second file.** The task document reached the number of formulas that the repository host typesets on one page (the formulas past about 1270 on a page are shown as source with an error). Amendment 4 was written into the task document on 2026-12-04 and moved here unchanged the same day, with two phrases of its opening paragraph reworded to name the task document. Amendment 5 was written here on 2026-12-04, amendment 6 on 2026-12-05, and amendment 7 on 2026-12-07, during the go of the stage.

## PLAN AMENDMENT 4 (2026-12-04; frozen before the Hessian print and the path rows)

This amendment folds the author's answer of 2026-12-04 (the section of that date in the [task document](m5_64_task_details.md); archived verbatim in [`../archive/d186/`](../archive/d186/)). It scores part a of OW64-2 on reading (ii) (§ I), adds the author's instruction to part b (§ II), and fixes the print the author offered and the maintainers took, the lowest eigenvalues of the lattice Hessian at the end of each K's print row at 96 nodes (§ III, the rows HE). It replaces the sentences listed in § IV; every other sentence of §§ 1 to 13, of amendments 1 to 3 and of the records of stages S and S2 stands. Of the notes that close that section, note 1 holds and is refined for the straight core (§ I); note 2 holds, except that its statement on the size of the soft eigenvalues was not tested (the quotients read at plan time bound them from above only, § III (4)); note 3 holds (§ III (9)). The amendment was audited in a fresh context before it was frozen; where a sentence carries a number of that audit it says so. **Plan-time probes:** one-dimensional line-core solves with the five terms apart; the energy of the six ends of stage S2 and of synthetic edits of them; on those ends, single Hessian-vector products, a power estimate of the largest eigenvalue and the Rayleigh quotients of the three translation vectors; full Hessians on toy grids of 8 and 12 nodes; the print's solver on four analytic states at 48 nodes. No relaxation, descent, repeat test, continuation or path search ran on a three-dimensional grid, and no search for the lowest eigenvalue ran on a stored end.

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

**(1) The operator.** With $m$ the free components (the six components of $M$ at the interior nodes, in the order the minimizer moved them, `(00, 01, 02, 11, 12, 22)`) and $E$ equation (1) with (2):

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

## PLAN AMENDMENT 5 (2026-12-04; the path stage cut to a compute budget, frozen before any row of the stage)

This amendment records a decision of the maintainers of 2026-12-04, made on cost alone before any row of the path stage ran: every go is held to a compute budget, and the path stage is cut to the set that fits it (§ I). A note on two goes of the path stage, drafted the same day and never part of the published plan, is withdrawn: one go covers the cut set. It fixes the run rules of that go (§ II), gives one rule to every rule, read, word and control of the plan and of amendments 1 to 4 that needed the direct lowering of the action (method 2) or a path row at $N$ = 144 (§ III), shows which words the cut set can still reach (§ IV), and states what it can no longer show (§ V). What is left out is filed as the backlog task [M5.67](m5_67_task_details.md), not dropped. Every other sentence of §§ 1 to 13, of amendments 1 to 4 and of the records of stages S and S2 stands. **No plan-time probe ran for it:** its numbers are the units of § 12, the design table of § 4, the reads of stage S at $N$ = 96 in its summary [`m5_64_stage_s.json`](../data/m5_64_stage_s.json), the tables of amendment 4, and arithmetic on them.

### I. The budget, and the set that runs

**The budget (the maintainers' rule).** One go is capped at 48 hours of wall time on one workstation, with everything the go covers counted at its caps: controls, rows, checks and reads. The queue itself must fit: a wall cap that would cut most of a queue is not a plan, and nothing that does not fit is planned or promised.

**The stage as amended does not fit.** In the units of § 12 (node-evaluations of equation (1) with its gradient, a read counting about one), the six path rows of amendment 3 § III at their caps are about $1.2 \times 10^{13}$: $9.4 \times 10^{11}$ per row at $N$ = 96 and $3.2 \times 10^{12}$ at 144, of which method 2 is $7.4 \times 10^5$ per node, about 70 percent of a row. That is many times what one go holds.

**The set that runs, under one go** (PATH1000-96 on the condition of "The estimate" below): the controls (§ III, rows 16 to 22); the three rows HE of amendment 4 § III, unchanged; then, at $N$ = 96 only, for K = 300, then 500, then 1000, method 1 of § 6 (b) (24 images, the climbing image) with the refinement of § 6 (d). **Method 2 (§ 6 (c)) is not run at any K. No path row at $N$ = 144 runs.** The rows are named PATH300-96, PATH500-96 and PATH1000-96; image 0 of each is the end of that K's print row at 96 (amendment 3 § III; for K = 1000 the stored end that PA1000-96 read).

**The size of the set at its caps**, in the units of § 12:

| Unit | Per Node At Its Cap | At $N$ = 96 |
| --- | --- | --- |
| Method 1: two evaluations per movable image per iteration, 22 images, 4000 iterations (§ 12) | $1.76 \times 10^5$ | $1.56 \times 10^{11}$ |
| Refinement: two rounds of at most five segments of six images (a closure interval of up to four images, § 6 (d) (ii), spans five segments), 2000 iterations, two evaluations | $2.4 \times 10^5$ | $2.1 \times 10^{11}$ |
| The reads of § 3 at the cadence of § 2: every image every 10 iterations, of method 1 (24 images) and of the sub-strings (30 images a round) | $2.2 \times 10^4$ | $1.9 \times 10^{10}$ |
| The action at subdivisions 4 and 8, the reads of the final path, the power estimate of amendment 4 § III (10) | under $2 \times 10^3$ | under $2 \times 10^9$ |
| **One path row** | $4.4 \times 10^5$ | $3.9 \times 10^{11}$ |
| **The three path rows** | | $1.17 \times 10^{12}$ |
| The three rows HE and control H1, about 6000 products each (amendment 4 § III (8)) | $1.2 \times 10^4$ each | $4.2 \times 10^{10}$ |
| The other controls (on toys, at $N$ = 48, and on synthetic fields through the readers at 96 and 97) | | under $10^9$ |
| **The set with three path rows** | | $1.2 \times 10^{12}$ |
| **The set with two path rows (K = 300 and 500)** | | $8.2 \times 10^{11}$ |

§ 12 priced a path row without its reads and its refinement at three segments a round; the audit of this amendment found that § 6 (d) (ii) allows five. With both, a row is about $4.4 \times 10^5 N^3$, not $3.2 \times 10^5 N^3$, and the three rows about $1.17 \times 10^{12}$. The set with three path rows is about a tenth of the six path rows of amendment 3 at their caps, and about eight times stage S2 at its caps ($1.5 \times 10^{11}$, amendment 3 § V).

**The estimate.** The print rows of stage S2 ran on the same evaluation code (`Soft.evaluate` of [`m5_64_energy.py`](../scripts/m5_64_energy.py), with the reads of § 3), one single-threaded process per row. By the wall time they took per node-evaluation (a machine number, kept out of this file) and a range for how a path row spreads over a coordinator and 11 workers (§ II; not measured, no path code existed), the set with two path rows at its caps is within the cap of 48 hours across the range, and the set with three only on the faster part of it. **So two path rows are planned, PATH300-96 and PATH500-96, and PATH1000-96 is in the queue on a condition:** it runs when the projection of the timing unit (§ II) holds the whole queue under the cap, and is trimmed at launch otherwise. Nothing beyond the two is promised. The estimate is not the run rule: the first unit of the go measures again, and the queue is trimmed before the launch when the projection passes the cap (§ II).

### II. The go: queue, budget check, parallel shape, memory, ends

| Place | Unit | Parallel Shape |
| --- | --- | --- |
| 0 | the timing unit (below) | the full pool |
| 1 | H1, H2, P1 (a), P2, P4, P5 with history (3) of A2, C9 (§ III, rows 16 to 22) | one process each, at most 12 at once |
| 2 | HE300-96, HE500-96, HE1000-96, each after H3 and H4 on its end (amendment 4 § III (9)) | three processes at once |
| 3 | PATH300-96 | one coordinator and 11 workers |
| 4 | PATH500-96 | the same |
| 5 | PATH1000-96 | the same |

The first path row starts when the three rows HE have ended or been cut, whatever their labels; each path row starts when the one before it has ended, whatever its word. **Failed controls** (§ 7: not met after three tries): a failed H1 or H2 gives NOT RUN to the rows HE, and the path rows start; a failed P1 (a) or P2 leaves method 1 without its guard (P2 guards the metric of method 1's equal-arc reset and of the action), so no path row runs and each reads CUT, not run; a failed P5 withholds the words of § 6 (f) (no label, the records printed); a failed C9 withholds the pin prints of A3; P4 is a print. A failed H3 on an end (PRODUCTS NOT CONTROLLED for its row HE) leaves the products of the power estimate on that same image 0 without their control: the path row of that K still runs, since the estimate sets only FIRE's largest step and the convergence words of method 1 guard the step, and its record carries "step from products not controlled".

**The timing unit (place 0).** Before any control, the go runs, on the queue's first path row PATH300-96: the power estimate of amendment 4 § III (10) on its image 0 (30 products, one process), then 20 iterations of method 1 from its initial path with the full pool, the two reads that fall in them included. It records wall times and counts only: no energy, force or read of it is logged or looked at, its state is discarded, and PATH300-96 starts again from its initial path at place 3 (the start is deterministic).

**The projection** is the wall time already spent, plus place 1 counted as one row HE at its cap (H1 is the largest control), plus place 2 counted as one row HE at its cap (the three run side by side), plus every path row in the queue at its cap in the units of § I; a node-evaluation of a path row is priced at the wall per node-evaluation of the 20 iterations, a product of a row HE at the wall per product of the power estimate.

**The trim.** While the projection passes 48 hours, the first unit of the cut order still in the queue is removed and the projection is recomputed. **The cut order:** PATH1000-96, then PATH500-96, then PATH300-96, then the three rows HE as one unit (they run side by side, so removing one of them saves nothing): the highest K first, so that the lowest K is read first, as the author ordered ("Keep your default: all three, lowest first."). The trim is made once, after place 0 and before place 1, before any read of any row; a trimmed row is not restored when an earlier row ends below its cap, so no read of the stage decides which rows run. A trimmed path row reads CUT (test 1 of § 6 (f)) and a trimmed row HE NOT RUN (test 1 of amendment 4 § III (6)), each with "trimmed at launch". The record lists every trimmed row, the projection before and after the trim, and the counts of the timing unit; no rate enters this file.

**The wall cap** is 48 hours from the go. What runs or waits when it passes is cut as § 12 states (a running row's state saved, a waiting row CUT, not run); by the projection this is the exception, not the plan.

**Parallel shape.** § 12 stands: a path row runs as one coordinator and up to 11 workers, each advancing its share of the images (two of the 22 movable images; in refinement, the up to 18 images of a round's sub-strings), and the path rows run one at a time; the rows HE run three at once and overlap no path row (amendment 4 § III (9)). Three path rows side by side, each with a coordinator and three workers, would use nine workers against eleven, and at the cap they would leave three partial rows, all CUT, where rows run one at a time leave whole rows in the cut order, the lowest K first.

**Memory.** By the rule of § 12: a path row at 96 holds about 5.0 GB with 24 images and at most about 12.7 GB if every image of two rounds of refinement is held in the three bands (84 images); the rows HE about 30 GB for the three, never beside a path row. The ceiling fixed at the go holds the larger; under a lower ceiling the rows HE run one after another, and the projection counts them so.

**How a path row ends** (every way; none needs a human decision mid-run):

| End | Rule | Word And Prints |
| --- | --- | --- |
| Trimmed at launch | not started | CUT, "trimmed at launch"; OW64-2 part a NOT SCORED, NOT RUN |
| Method 1 CONVERGED, no segment under (i) or (ii) of § 6 (d) | the final path is method 1's path | the word of § 6 (f), the records of § 6 (e), the action |
| Method 1 CONVERGED, refinement run | a sub-string that ends CONVERGED is kept; one that reaches its cap of 2000, or meets a non-finite value, is discarded and its round counts (§ 6 (d)); after two rounds, (i) still open reads B CHANGE UNRESOLVED and (ii) prints UNDER-SAMPLED | the word of § 6 (f) on the refined path |
| Method 1 CAPPED (4000), STALLED or ABNORMAL | no refinement (it follows CONVERGED only); the next row starts | NOT CONVERGED, with its end word, $\Delta E$, $S$, $k_q$, $k_u$ and the B reads |
| Cut by the wall cap during method 1 | the state saved | CUT |
| Cut by the wall cap during refinement | the round under way is discarded; method 1's converged path with the complete rounds is saved | CUT; the records of § 6 (e) on that path printed, marked "cut in refinement"; OW64-2 part a NOT SCORED, NOT RUN |

### III. What needed method 2 or a row at $N$ = 144, and the rule for each

Four rules: **unchanged**; **method 1 only** (read on method 1's final, refined path, one per path row); **not computed** (filed in [M5.67](m5_67_task_details.md)); **replaced** (the replacement in full). A section here names the plan's § unless an amendment is named. This table is the list of the sentences this amendment replaces (rows 41 to 44 were added by its audit).

| # | Section | Item | Rule |
| --- | --- | --- | --- |
| 1 | § 1, fact 12, "Rule It Gives" | "the path stage runs both methods and reports both, each as an upper bound" | **Replaced:** the path stage runs method 1 only and reports its action with the sentence of § 6 (a); fact 12 becomes a limit (§ V) |
| 2 | § 1, limit (4); the two sentences of an action | the action of one path, the quadrature difference beside it | **Unchanged**, on method 1's action |
| 3 | § 1, definition of done | "every row of the stages the go covers run to an end word or recorded CUT" | **Unchanged**; a trimmed row is recorded CUT, "trimmed at launch" (§ II) |
| 4 | § 2, row "The holonomy" | reads "every 10 iterations of a method, every image of each final path and of each refinement" | **Method 1 only:** every 10 iterations of method 1 and of each sub-string; every image of the final path |
| 5 | § 6, "Which rows"; amendment 3 § III, "two rows per K ($N$ = 96 and 144)" | the print path rows | **Replaced:** PATH300-96, PATH500-96, PATH1000-96, queued from K = 300, trimmed and cut from K = 1000 (§ II). The gate HOLDS AT K stands; all three K read it (findings of stage S2, § 4) |
| 6 | § 6 (a), the action | what is printed | **Method 1 only.** Printed on its final path: $S$ at subdivision 8, the quadrature difference against subdivision 4 (QUADRATURE NOT SETTLED above $10^{-3}$ relative), $M_{\mathrm{eff}}$ per segment, the exit $s_x$, $\tau$, and the cases of the table of § 6 (a). **The number is** the action of one piecewise-linear path of the lattice functional (a converged, refined minimum-energy path from the end of a print row): an upper bound on that functional's least action over paths, up to the quadrature difference (the print sentence of § 1). **It is not** lowered (no method 2 ran from it), a least action, known to be close to one (fact 12), a lower bound, a bound of either sign on the model's least action (cores below the gate), or a bound on a rate |
| 7 | § 6 (b), method 1 | | **Unchanged** (the products and the power estimate of amendment 4 § III (10)) |
| 8 | § 6 (c), method 2; amendment 3 § III, its perturbation of $10^{-5}$ | | **Not computed** |
| 9 | § 6 (c), "The least action over paths is at most the action of the lowered path, which is at most ... the action of the minimum-energy path" | | **Replaced:** the least action over paths of the lattice functional is at most the action of method 1's path, to the quadrature difference; nothing here bounds how far above it that action lies |
| 10 | § 6 (d), "before method 2 starts"; "method 2 starts from that refined path; method 2's own path is not refined" | | **Replaced:** the refinement closes the row, and the refined path is method 1's final path; its triggers, caps and rounds are unchanged |
| 11 | § 6 (e), "on the final path of each method"; "The action: $S$ of each method" | | **Method 1 only** |
| 12 | § 6 (f), "A word is read on the final path of each method separately" | | **Method 1 only:** one word per path row |
| 13 | § 6 (f), test 3, NOT LOWER | a comparison of the two methods | **Not computed:** method 2 only, never reached |
| 14 | § 6, "The number of the task", "from the finest such grid, with the coarser rows' prints beside" | a comparison of grids | **Unchanged** and inert: no reported row (§ 6), one grid |
| 15 | § 8 | OW64-2 on the print path rows | **Replaced:** OW64-2 is read on method 1's paths at 96: three words of part a, three of part b (rows 24 to 29); nothing else is scored |
| 16 | § 7, P1 (a), method 1 on the toy | | **Unchanged**, runs. Its failing input for method 1 is the factor 2 removed from the action ($S_x / \sqrt 2$ = 0.1124 against 0.158944; arithmetic, not run at plan time). The Euclidean metric cannot fail (a): its path lies on the $x$ axis, where the two metrics agree; P2 guards method 1's metric |
| 17 | § 7, P1 (b) and (c) | the lowering near the string; the lowering to the other axis | **Not run:** they guard method 2 only |
| 18 | § 7, P2, the metric | | **Unchanged**, runs: it guards $M_{\mathrm{eff}}$, the action, and the equal-arc reset of method 1 and of its sub-strings |
| 19 | § 7, P3, the action's gradient | | **Not run:** it guards method 2 only |
| 20 | § 7, P4, the quadrature | | **Unchanged**, runs (a print of the rule of § 6 (a)) |
| 21 | § 7, P5, "NOT CONVERGED and NOT LOWER are set from the methods' end values" | | **Replaced:** NOT CONVERGED is set from method 1's end values; the NOT LOWER input is not run |
| 22 | § 7, C9; A2, history (3); amendment 4, H1 to H4; C8, "(192 at the go if any row needs it)" | | **Unchanged**; C9 and history (3) run with the path controls (D1 of the records); no row needs C8 at 192 |
| 23 | A2, "per row and per path method", $k_q$ and the word under the wide signal; A3, the prints "on the final path of each method of each print row" | | **Method 1 only**, at 96 |
| 24 | Amendment 3 § IV, part a: "On image $k$ of the final path of each method"; "One word per method and path row" | | **Method 1 only:** read on method 1's final path (the kept refined images included), with $k_u$ and the highest image of that path; one word per path row, three in all. Tests 1, 2 and 4 of amendment 3 and tests 5 and 6 of amendment 4 § I unchanged |
| 25 | Amendment 3 § IV, part a, test 3: $E(k_u) - E_0 \lt 0.2$, "ten times the energy the amended perturbation of § III puts in an image" | its basis was method 2's perturbation | **Unchanged** at 0.2; no image of method 1 carries a perturbation (image 0 is an unperturbed end, the initial path linear), so 0.2 stands as the plan's choice with no basis on these rows |
| 26 | Amendment 4 § I, the point closures on the ends at 144 (the vacuum-region closure of K = 300 that reads NOT MET) | | **Unchanged**, a plan-time print; no path row starts from an end at 144 |
| 27 | Amendment 3 § IV, part b: "One word per method, grid and pair of K with path rows" | | **Replaced:** one word per pair of K at $N$ = 96 on method 1's paths, three pairs (300 and 500; 300 and 1000; 500 and 1000, the author's pair). The tests and the band rule are unchanged: the band of C8 is stated in spacings, C8 was met at 96, 97 and 144, and no word or band of part b used the grid at 144 except as a grid to read on. A pair with a trimmed or cut row takes its word from the test order of amendment 3 § IV as written (NOT SCORED, NOT RUN with no path row; NOT SCORED, ONE K with path rows at one K; then NOT SCORED by a path word); no rule is added |
| 28 | Amendment 3 § IV, part b, "What can be said in advance": one spacing is reached only at K = 300, $N$ = 144 | | **Replaced:** at 96 no design ratio reaches one spacing (0.73, 0.64, 0.54 at K = 300, 500, 1000), and LATTICE-LIMITED is the word the record makes likely on every pair (§ IV) |
| 29 | Amendment 4 § II, "the prediction of a $K^{-1/4}$ ratio is untested on these grids" | | **Replaced:** "the prediction of a $K^{-1/4}$ ratio is untested on this grid ($N$ = 96)", beside the same three words |
| 30 | Amendment 4 § II, "print path rows at K = 300, 500 and 1000, two grids each, queued from K = 300 and cut from K = 1000" | | **Replaced** by row 5 |
| 31 | Amendment 4 § III (8), "The ends at 144 nodes are left out ... a later amendment can add them" | the rows HE at 144 | **Not computed** |
| 32 | Amendment 4 § III (9), "then the path rows in the order of amendment 3 § III"; "The wall cap fixed at the go covers the rows HE" | | **Replaced** by § II: places 0 to 5, the cap of 48 hours |
| 33 | Amendment 4 § III (10), the power estimate of each path row; its reads at 144 | | **Unchanged** at 96; the reads at 144 stay plan-time prints |
| 34 | Amendment 4 § V, "Open to the author", point (2), on a point closure at K = 300 on 144 nodes | | **Unchanged**, a plan-time point for the results post |
| 35 | § 9, XE6 and XE8 | | **Unchanged**, on the three path rows |
| 36 | § 9, XE7, "the lowered action is below the string's by more than 5 percent" | a comparison of the two methods | **Not computed:** not scored |
| 37 | § 11, blindspot: "Unvalidated instrument" (the lowering); "Artifact read as result" (the step of the path methods, guarded by "two methods and the convergence words") | | **Replaced:** the lowering is not run; the step is guarded by method 1's convergence words and P1 (a); the distance of one method's action from the least action is a limit (§ V), not a guarded artifact |
| 38 | § 11, consumers, "P1 to P5" for the print rows' numbers; research body, `m5_64_path.py` "(stage P, P1 to P4)" | | **Replaced:** P1 (a), P2, P4, P5; `m5_64_path.py` holds method 1, the refinement, the action, P1 (a), P2, P4 and the path inputs of P5. The lowering and P3 are not written |
| 39 | § 12, the size of a path row, the queue, the cut order ("method 2 of the print row at 144, then its method 1, then method 2 at 96, then its method 1"), the memory at 144 | | **Replaced** by §§ I and II |
| 41 | § 7, "R1, R2, P1 and P4 run first; ... P2, P3 and P5 before any row" | the order of the controls | **Replaced** for the path stage by the queue of § II: the timing unit of place 0 runs 20 iterations of method 1 before P1 (a) and P2, records wall times and counts only, and its state is discarded, so nothing of an unguarded instrument enters the record; P1 (a), P2, P4 and P5 run before any path row |
| 42 | § 8, "the word of each method, $\Delta E$, and $S$ of both methods" | | **Method 1 only** |
| 43 | § 11, faults, "on the lattice functional (P2 to P4) before any path row" | | **Replaced:** P2 and P4 |
| 44 | A2 (4), the thin-ring variant of the histories | | **Unchanged**: history (3) runs as A2 writes it, its variants included |
| 40 | The note "The goes of the path stage" (2026-12-04, drafted below amendment 4, never part of the published plan) | two goes | **Withdrawn:** one go covers the cut set |

### IV. Which words the rows at 96 can reach

**The geometry of record at 96.** The design half-gap radius over the spacing is 0.73, 0.64 and 0.54 at K = 300, 500 and 1000 (§ 4). The record of stage S2 holds no closure core: no print row read a closure, and the top gap stayed above 0.54 at every node of every end. The closure cores of record at 96 are those of stage S at its first closure ([`m5_64_stage_s.json`](../data/m5_64_stage_s.json)): $\rho_t$ = 0.91 spacings (K = 150), 0.81 (300), 0.67 (500), none at 1000 (B kept), each 1.04 to 1.11 times its design ratio. The one read at or above the gate in the record, 1.70 spacings on S300-144, was at the onset of a closure, about 1.5 times its design ratio, and fell below the gate two reads later. These are static descents from the seed, not paths: they set the scale, not the word.

**The words of a path (§ 6 (f), method 1).**

| Word | An Outcome Of A Row At 96 That Reaches It | In The Geometry Of Record |
| --- | --- | --- |
| CUT | the trim, the cap, or a failed P1 (a) or P2 | rules of § II |
| NOT CONVERGED | method 1 at its cap of 4000, STALLED or ABNORMAL | no path has run; P5 sets it from end values |
| START NOT AT MINIMUM | a dip below $E_0$ before the highest image beyond $10^{-8} \lvert E_0 \rvert$ | possible: the ends are not stationary (amendment 4 § III (1)), and a row HE may read a direction of negative curvature |
| B CHANGE UNRESOLVED | B changes between two images with no signal after two rounds | reached by P5 on synthetic sequences |
| ORDER NOT READ | the first slip signal and the first closure on one image | the static word of S150-96 and S300-96 |
| LATTICE SLIP | a slip signal first | the static word of S500-96 |
| CLOSURE AFTER EXIT | the first closure past the exit | reached by P5 |
| UNRESOLVED CLOSURE, PRINT | a closure first, $\rho_t \lt 1.25 h$ at $k_u$ | the likely closure word: every read of record at 96 lies below 1.25 h |
| GAP CLOSURE, PRINT | a closure first, $\rho_t \ge 1.25 h$ at $k_u$, with the conditions on B and on robustness of test 10 of § 6 (f) | needs 1.71 (K = 300) to 2.31 (K = 1000) times the design radius, above every onset read of record at 96: **reachable, not expected** |

**Part a of OW64-2 (reading (ii)), on the ends at 96** (amendment 4 § I): MET is reached by a relaxed straight core ($\rho_{ii}$ = 1.022 to 1.041), by a point closure of one spacing in the vacuum region (2.05 to 7.42) and by a point closure at the core's least gap of two or three spacings (1.51 to 14.15); NOT MET by a point closure at the core's least gap of one spacing (0.098, 0.170, 0.342 at K = 300, 500, 1000). Both words are reachable at each K on the row's own image 0, and which one is set by the size and the place of the closing core against the spacing (the sentence of amendment 3 § IV, kept). The NOT SCORED words follow the path words above; BARRIER BELOW FLOOR needs a first closure within 0.2 of $E_0$.

**Part b of OW64-2, per pair at 96.** With $r_1$ and $r_2$ the reads of $\rho_t$ at $k_u$ in spacings at the lower and the higher K (one spacing for both), the band rule gives:

| Word | Reads That Reach It | Against The Design At 96 |
| --- | --- | --- |
| NOT SCORED, NOT RUN; NOT SCORED, ONE K; NOT SCORED | no path row; path rows at one K (the trim); a path word other than the two closure words | reachable by the trim and by the path words |
| LATTICE-LIMITED | $r_1 \lt 1.0$ or $r_2 \lt 1.0$ | the likely word on every pair |
| NOT RESOLVED, POINT CORE | both at least 1.0, a point at $k_u$ | needs both reads at least 1.37 (K = 300), 1.56 (500) or 1.85 (1000) times design |
| NOT RESOLVED | both at least 1.0, the band holding the predicted ratio and 1: for one, $r_1 = r_2 = 1.0$ on 300 and 500 or on 500 and 1000 | the same |
| NOT MET | both at least 1.0, the band without the predicted ratio: $r_1 = r_2 = 1.0$ on 300 and 1000 (band 0.76 to 1.32 against 0.740); $r_1 = 1.0$ with $r_2 \gt 1.101$ on 500 and 1000, $r_2 \gt 1.150$ on 300 and 500 | the same |
| MET | the band holding the predicted ratio and not 1: $r_2 = 1.0$ with $r_1 \ge 1.305$ on every pair, and at most 1.47, 1.54 or 1.74 by pair (the audit of this amendment) | needs 1.79 (K = 300) or 2.03 (K = 500) times design at the lower K; the reader returns $\rho_t$ in steps (the lowest value at or above one spacing is 1.021), which raises these to 1.333 spacings, 1.82 and 2.07 times design |

**Named.** Every word of part b other than LATTICE-LIMITED and the NOT SCORED words is reachable by the rule but not in the geometry of record: at 96, LATTICE-LIMITED **cannot be expected to fail** on any pair. The author expected as much of these grids: the ratio "will most likely read "not resolved" whichever pair runs" (the author's phrase, not the plan's word NOT RESOLVED, which needs both reads at one spacing). It is reported with "untested on this grid" (row 29 of § III) and is not evidence for or against the prediction. GAP CLOSURE, PRINT is reachable and not expected. The labels of the rows HE are unchanged with their reachability (amendment 4 § III (6)).

### V. What the cut set cannot show

| Limit | Reason | Filed |
| --- | --- | --- |
| No least action over paths, and no lowering of the action near the string | method 2 not run; the only action is a minimum-energy path's, which on the toy of P1 lies 56 percent above the least action (0.1589 against 0.1020, fact 12) | [M5.67](m5_67_task_details.md) |
| No read of how $\Delta E$, $S$, $k_u$, $\rho_t$, the budget by term or the words change with the grid | one grid | M5.67 |
| The grid with the larger cores: the one design ratio of the path rows above one spacing (K = 300, $N$ = 144, 1.10) and the grid of the one core of record at the gate (S300-144) | the rows at 144 cut on cost; the author: "The lowest $K$ has the largest core, so it is the most informative row for the budget" (the budget by term of OW64-2, not a compute budget), and the largest core of the rows was at 144 | M5.67 |
| Part b of OW64-2 as a test | LATTICE-LIMITED cannot be expected to fail at 96 (§ IV); cores of 1.25 spacings need 164 to 223 nodes (amendment 4 § II), and under the band rule of amendment 3 MET needs more than that: about 2.5 spacings at the lower K for the pair 300 and 500, 1.9 for 500 and 1000 (the audit of this amendment) | M5.67 (the rows on finer grids, which state this limit) |
| GAP CLOSURE, PRINT | not expected at 96 (§ IV) | M5.67 |
| The Hessian print on the ends with the larger cores | the rows HE at 144 left out | M5.67 |
| Any row trimmed at launch | the projection (§ II) | listed in the record; M5.67 |

### VI. What was known, faults, deviations, not computed, open to the author

**Known when this was written:** the plan, amendments 1 to 4, the records of stages S and S2, the author's answers up to 2026-12-04, and the maintainers' decision of 2026-12-04. Nothing of the path stage had run and no script of it existed. **The cut was made on cost alone, before any path read:** which rows run follows from the units of § 12 and the cap, not from a number any path could give. It was not blind to the design table of § 4 and the reads of stage S, which show that it removes the grid with the larger cores (§ V), nor to the plan-time reads of amendment 4 § I on the ends at 144, among them the one point closure that reads NOT MET (K = 300, in the vacuum region), which no path row of the cut set starts from; 96 was kept over 144 on cost (a path row at 144 costs 3.4 times one at 96 in node-evaluations, with about 3.4 times its memory).

**The fault this amendment answers.** § 12 sized the path rows (two rows, $4.1 \times 10^{12}$), amendment 3 § III raised them to six ($1.2 \times 10^{13}$), and amendment 4 § III (9) left the wall cap to the go: no section set the size against a limit, so the queue frozen for the go could not run within any cap one go holds, and its cut order would have removed most of it. The note on two goes split the rows without sizing either go. **The rule here:** every go of this task states the size of what it covers at its caps in the units of § 12, holds what it plans under 48 hours across the range of an estimate from a class of record, measures again in its first unit, and trims before the launch by a cut order fixed in advance (§§ I, II).

**Deviations.** None at the plan. **The audit.** This amendment was audited in a fresh context before the go (no blocker; four major findings, among them the size of the refinement and the wording of the trim; fourteen minor); all were folded and the folds were not audited again.

**Not computed.** Method 2 at every K, with P1 (b), P1 (c), P3 and XE7; the path rows at $N$ = 144; the rows HE at 144; path rows on finer grids (amendment 4 § II); PATH1000-96 where the projection trims it; a least action over paths, or a lowered action; any comparison of grids or of methods; any machine rate or time in this file other than the cap; and everything amendment 4 § V lists. The first four are filed in [M5.67](m5_67_task_details.md).

**Open to the author.** Nothing has to be asked before the go; the plan post of the stage states the cut and asks whether the set is the most useful one for one go. For the results post of the path stage: the cut and its reason (cost); the action of each path as the action of a minimum-energy path, an upper bound that no lowering tested; part b expected LATTICE-LIMITED at 96 and recorded as untested on this grid; the backlog task M5.67.

## PLAN AMENDMENT 6 (2026-12-05; the author's answer folded, one path row at 144 nodes on a fit rule, frozen before any row of the path stage)

This amendment folds the author's answer of 2026-12-05 to the five questions of the plan post of 2026-12-04 ([discussioncomment-20166476](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20166476); archived verbatim in [`../archive/d186/`](../archive/d186/)) and records the maintainers' reading of it, made on the author's words and on cost before any row of the path stage ran. It adds one path row at $N$ = 144 in a reduced form, on a rule that decides at the launch whether it fits (§ II); gives one rule to every rule, read, word and control of the plan and of amendments 1 to 5 that assumed 24 images, the refinement of § 6 (d) or $N$ = 96 for a path row (§ III); shows which words the new row can reach (§ IV); fixes it as a machine job (§ V); and states what the set gains and gives up (§ VI). Every other sentence of §§ 1 to 13, of amendments 1 to 5 and of the records of stages S and S2 stands. **Plan-time probe:** method 1 of § 6 (b) on the toy of P1 at 12, 24 and 32 images, by separate plan-time code (§ III). No field of the lattice was evaluated, relaxed or read for this amendment; its other numbers are the units of § 12, the tables of amendments 4 and 5, the design table of § 4, the record of stage S, and arithmetic on them.

### I. The author's answer

| # | Question Of The Plan Post | The Author's Words | What It Changes |
| --- | --- | --- | --- |
| 1 | the added condition of reading (ii), a positive change of the top-gap term | "Yes. A term whose change is not positive carries no barrier, so the added condition belongs in (ii). Please keep printing which of the five changes is the largest." | none: amendment 4 § I stands, the largest of the five changes printed |
| 2 | the Hessian print as fixed | "Yes, as fixed. Your recorded sentence is more accurate than "a minimum". The overlaps with shifts and rotations are what make a soft value readable." | none: amendment 4 § III stands |
| 3 | the set of one go | "Your set, in your order, with one preference. Your timing unit will tell whether K = 300 at N = 144 (the only row with a core above one spacing, 1.10) fits one go with 12 images and no further refinement. If it does, we would rather have that one resolved row than K = 500 and 1000 at N = 96, whose cores are 0.64 and 0.54 spacings. If it does not fit, run your set." | § II |
| 4 | the action of ask (a) | answered for both actions, with an optional second value of the eigenvalue-gradient coefficient | none here: it concerns [M5.68](m5_68_task_details.md) |
| 5 | the readings of "frozen block" and "box radius" | "Yes, both readings are ours." | none here: both readings belong to M5.68 |

On the plan-time reads of amendment 4 § I the author wrote "So (ii) is a weak discriminator even in the continuum." and "I agree that none of these words is evidence either way. Printing the ratio beside every word is what makes them useful." Nothing changes: the word of part a keeps the standing amendment 4 § I gives it, with $\rho_{ii}$ printed beside it.

**The maintainers' reading of answer 3.** (1) A new row, PATH300-144-12: method 1 of § 6 (b) at K = 300 on $N$ = 144 with 12 images, the climbing image kept, and "no further refinement" read as § 6 (d) not run on it. (2) "Your timing unit will tell whether ... fits one go" is read as the fit rule of § II, made once at the launch. (3) "rather ... than K = 500 and 1000 at N = 96": PATH1000-96 is not in this amendment's queue. It can run only under the fallback of § II (test 3 of the fit rule), which is amendment 5's set as written, PATH1000-96 on its condition included (the author's "If it does not fit, run your set."); where it does not run it is filed in [M5.67](m5_67_task_details.md). PATH500-96 stays after the new row, on a condition, the first unit trimmed: the plan's reading, beyond the author's words, which rank the new row above both and do not say whether K = 500 at 96 should also run when the go holds it (§ VII). (4) "resolved" is the author's word. By the gate of § 4 (a design ratio of 1.5, about 197 nodes at K = 300; amendment 4 § II) the row is a print, and every number of it is marked so. What a design core of 1.10 spacings changes: it is the one design core of the path rows at or above one spacing, the threshold at which part b reads a core (amendment 3 § IV), and the lowest read of $\rho_t$ that passes the gate of GAP CLOSURE, PRINT (1.25 spacings) is 1.289 spacings (the reader of § 3 (g) returns $\sqrt{n} / 4 - 1/8$ spacings, $n$ a sum of three squares, so 31 is not reached), 1.17 times it, against 1.76 times the design core of K = 300 at 96. What it does not change: no reported row, no barrier of the model, and the print sentence of § 1 on every action.

### II. The row, the size, the queue and the fit rule

**PATH300-144-12.** Method 1 of § 6 (b) at K = 300 on $N$ = 144: 12 images (image 0 the end of PB300-144, image 11 the vacuum, 10 movable), the linear initial path, the climbing image from iteration 500, the step from the power estimate of amendment 4 § III (10) on its own image 0 (184 at plan time), the caps and end words of § 6 (b) with the two clauses of § III (rows 2 and 3). No refinement and no method 2. The reads of § 3 at the cadence of § 2 on its 12 images.

**The size**, in the units of § 12 (node-evaluations of equation (1) with its gradient, a read counting about one; $144^3 = 2.99 \times 10^6$):

| Unit | Per Node At Its Cap | At Its Grid |
| --- | --- | --- |
| Method 1 of PATH300-144-12: two evaluations per movable image per iteration, 10 images, 4000 iterations | $8.0 \times 10^4$ | $2.4 \times 10^{11}$ |
| Its reads: 12 images every 10 iterations | $4.8 \times 10^3$ | $1.4 \times 10^{10}$ |
| Its action at subdivisions 8 and 16, the reads of its final path, its power estimate | under $10^3$ | under $3 \times 10^9$ |
| **PATH300-144-12** | about $8.5 \times 10^4$ | $2.5 \times 10^{11}$ |
| PATH300-96, and PATH500-96, each (amendment 5 § I) | $4.4 \times 10^5$ | $3.9 \times 10^{11}$ |
| The three rows HE and H1 (amendment 5 § I) | | $4.2 \times 10^{10}$ |
| The other controls with H3 on the end of PB300-144, the two timing units, the subsample print (§ III) | | under $4 \times 10^9$ |
| **The queue without PATH500-96** | | $6.9 \times 10^{11}$ |
| **The queue with PATH500-96** | | $1.08 \times 10^{12}$ |

Against amendment 5's set: $8.2 \times 10^{11}$ with two path rows and $1.2 \times 10^{12}$ with three. The new row is about 0.65 of a path row at 96 in node-evaluations: 3.4 times the nodes, under half the images, no refinement.

**The queue.** Each unit starts when the one before it has ended (the rows HE: ended or cut), whatever its word or label.

| Place | Unit | Parallel Shape |
| --- | --- | --- |
| 0 | the timing unit: (a) of amendment 5 § II, on PATH300-96; (b) the same on PATH300-144-12: the power estimate on its image 0, then 20 iterations of method 1 from its initial path, the two reads that fall in them included | (a) the full pool; (b) one coordinator and 10 workers; both with the reads at once of equation (13) (§ V) |
| 1 | H1, H2, P1 (a), P1 (a12), P2, P4, P5 with history (3) of A2, C9, H3 on the end of PB300-144 | one process each, at most 12 at once |
| 2 | HE300-96, HE500-96, HE1000-96, each after H3 and H4 on its end | three processes at once |
| 3 | PATH300-96, then the subsample print of § III | one coordinator and 11 workers; the print one process |
| 4 | PATH300-144-12 | one coordinator and 10 workers, the reads at once of equation (13) (§ V) |
| 5 | PATH500-96, on the condition of the fit rule | one coordinator and 11 workers |

Timing unit (b) records wall times and counts only, as (a) does: no energy, force or read of it is logged or looked at, its state is discarded, and PATH300-144-12 starts again from its initial path at place 4 (the start is deterministic). **If timing unit (b) fails** (a non-finite value, a worker that ends without a result, or a start that the memory ceiling does not admit), PATH300-144-12 reads CUT, "timing unit failed", and test 3 of the fit rule applies, priced by unit (a); the record names the failure and no state of (b) is read. **If timing unit (a) fails** (the same causes), the go does not start and the plan returns for an amendment: at that point nothing of any row has been read, since a timing unit records wall times and counts only.

**The projection.** With $W_0$ the wall time spent at the trim (place 0 included), $m$ = 1 when the three rows HE run side by side and $m$ = 3 when the ceiling fixed at the go makes them run one after another (amendment 5 § II, "the projection counts them so"), $T_{\mathrm{HE}}$ one row HE at its cap (6000 products, priced at the wall per product of the power estimate of (a)), $n_{96} = 3.9 \times 10^{11}$ and $n_{144} = 2.5 \times 10^{11}$ the node-evaluations of a path row at its cap, and $c_{96}$, $c_{144}$ the wall per node-evaluation measured by the 20 iterations of (a) and of (b):

```math
P_4 = W_0 + (1 + m) \ T_{\mathrm{HE}} + n_{96} \ c_{96} + n_{144} \ c_{144} , \qquad P_5 = P_4 + n_{96} \ c_{96} \qquad (12)
```

$P_4$ holds places 0 to 4 and $P_5$ adds PATH500-96; place 1 counts one row HE (H1 is the largest control) and place 2 counts $m$. Each class is priced by its own timing: the row at 144 runs one image per worker on 10 workers, the rows at 96 two images per worker on 11, each with its own count of reads at once by equation (13) (§ V). The 20 iterations of each timing unit hold two reads, the rows' cadence, under the same count, so $c_{96}$ and $c_{144}$ carry the wall of the reads. The refinement of a row at 96 is priced at method 1's count; where its own count is lower (the table of § V), the projection is low by the extra waves of the sub-strings' reads, which are $1.2 \times 10^4$ of the row's $4.4 \times 10^5$ node-evaluations per node: under 5 percent of a row at the counts of that table.

**The fit rule** (a run rule, made once, after place 0 and before place 1, before any read of any row), by the first test that holds:

| Test | Condition | The Queue |
| --- | --- | --- |
| 1 | $P_5$ at most 48 hours | places 0 to 5 |
| 2 | $P_4$ at most 48 hours | places 0 to 4; PATH500-96 reads CUT, "trimmed at launch" |
| 3 | otherwise | PATH300-144-12 reads CUT, "trimmed at launch"; the queue, the projection, the trim and the cut order of amendment 5 § II apply as written to the rest (PATH500-96 at its place 4 and PATH1000-96 at its place 5 on its condition); the subsample print of § III is not run |

**The cut order inside this queue.** At the trim, PATH500-96 is the one unit removed (test 2); past it the queue is amendment 5's (test 3), whose trim removes PATH1000-96, then PATH500-96, then PATH300-96, then the rows HE. A trimmed row is not restored, also when a control removes a row after the trim (§ V). At the wall cap of 48 hours from the go (the exception, by the projection) the end of the queue goes first: PATH500-96, PATH300-144-12, PATH300-96, the rows HE, as § 12 states (a running row's state saved, a waiting row CUT, not run). The record lists every trimmed row, $P_4$ and $P_5$ before and after the trim, and the counts of both timing units; no rate enters this file.

**The edge case.** $P_4$ can pass 48 hours while the same sum without PATH300-96 does not: the row at 144 would then fit only in place of PATH300-96. The author's words for a row that does not fit are "If it does not fit, run your set.", so test 3 applies, and the case is put to the author (§ VII). The record prints that sum beside $P_4$, so that the case shows.

### III. Every rule that assumed 24 images, refinement or 96 nodes

Three rules: **unchanged**; **changed** (the replacement in full); **not computed**. A row applies to PATH300-144-12 only unless it says "every path row". This table is the list of the sentences this amendment replaces.

| # | Section | Item | Rule |
| --- | --- | --- | --- |
| 1 | § 6 (b); amendment 5 § I | "24 images" | **Changed:** 12 images, as § II; every other clause of § 6 (b) unchanged |
| 2 | § 6 (b), the equal-arc reset (every path row) | silent on the climbing image | **Changed, every path row:** from the climb on, the reset holds the climbing image and spaces each side of it apart. The reason: a reset that moves the climbing image back to its place of equal arc undoes the climb, or, when the climb carries it past a neighbor, leaves a folded path with two images almost on each other. Plan time, with FIRE as row 3 fixes it and only the reset changed: at 24 images the reset undid the climb (CAPPED, the climbing image back at its place of equal arc, $\Delta E$ $3.4 \times 10^{-4}$ below the saddle, the value of that place); at 12 and 32 images method 1 converged on the saddle through a folded path, the least separation of adjacent images 0.030 and 0.085 of their mean. At 24 images the audit's own code converged on the saddle with a least separation of 0.889 of the mean, no fold: there the fault depends on the implementation (CAPPED in one code, converged in the other), and the guard of row 10 is shown to fail at 12 and 32 images only. P1 gains a clause that fails on the fold (row 10) |
| 3 | § 6 (b), FIRE "its standard constants" (every path row) | the standard reset at a power of zero or less | **Changed, every path row:** only a negative power resets FIRE; a step of zero power leaves the step and the mixing unchanged. Plan time: on the toy's axis the perpendicular force is exactly zero before the climb, the standard reset halved the step at every iteration, and method 1 ended CAPPED with no image moved ($\Delta E$ $2.1 \times 10^{-2}$ below the saddle at 12 images, $3.4 \times 10^{-4}$ at 24) |
| 4 | § 6 (d), refinement | | **Not computed** on this row; its triggers (i) and (ii) are read on the 12 images and printed |
| 5 | § 6 (f), test 5 | B CHANGE UNRESOLVED, "after refinement" | **Changed:** on this row test 5 reads "B changes between two adjacent images with no signal read" and gives B CHANGE BETWEEN IMAGES, NOT REFINED, PRINT, with the two images, their $\ell$ and their $h_{\min}$. It is not B CHANGE UNRESOLVED, which says that two rounds of refinement failed. For OW64-2 it is a path word other than the two closure words |
| 6 | § 6 (d) (ii); § 6 (e), "The sheet" | UNDER-SAMPLED after two rounds | **Changed:** where the closure interval holds fewer than 5 images, its duration and area print UNDER-SAMPLED, NOT REFINED with the count of images |
| 7 | § 6 (e), "on every image, the refined ones included"; § 2, the holonomy (amendment 5 row 4) | | **Changed:** the 12 images; reads every 10 iterations of method 1 and on every image of the final path; no sub-string exists |
| 8 | § 6 (a), the action at subdivisions 4 and 8 | | **Changed:** subdivisions 8 and 16; $S$ at 16 reported; QUADRATURE NOT SETTLED above $10^{-3}$ relative between 8 and 16. Plan time, the toy at 12 images: 4 against 8 differ by $2.8 \times 10^{-3}$, 8 against 16 by $7.6 \times 10^{-4}$, and $S$ at 16 lies $6.5 \times 10^{-4}$ below $S_x$; 11 segments of 16 hold 176 sub-points against 184 for 23 segments of 8 |
| 9 | § 6 (a), the number; amendment 5 row 6, "a converged, refined minimum-energy path" | | **Changed:** the action of one piecewise-linear path through the 12 images of a converged, unrefined path of method 1: an upper bound on the lattice functional's least action over paths, up to the quadrature difference, as the print sentence of § 1 states. Its segments are about twice as long as at 24 images: on a path that turns by an angle $\theta$ over a segment, the chord is shorter than the arc by about $\theta^2 / 24$ of it, four times the effect at 24 images, and its sign on $S$ is not known. The toy's path is straight and does not show this |
| 10 | § 7, P1 (a) (every image count) | "$`S_x`$ within $10^{-3}$ relative" | **Changed:** also CONVERGED; $\Delta E$ at the climbing image within $10^{-6}$ relative of the saddle's 0.053245 (plan time at 24 and 32 images: $2 \times 10^{-16}$); and the least separation of adjacent images in the metric at least 0.5 of their mean (plan time: 0.988 at 24 images, 0.985 at 32; with the reset of row 2 replaced, 0.085 at 32, a fold). The toy's linear initial path is its minimum-energy path, so $S$ alone passes with no image moved (plan time at 24 images under the standard reset that row 3 replaces: CAPPED, $S$ $4.4 \times 10^{-4}$ low). With the quadrature as the plan-time code of this amendment wrote it (trapezoid on the sub-points), $S$ at 24 images read $6.4 \times 10^{-4}$ low, against $2.0 \times 10^{-4}$ at plan time by another rule: inside the bar, with less margin |
| 11 | § 7 | | **Added:** P1 (a12), below |
| 12 | § 7, P5 | its B CHANGE UNRESOLVED sequence | **Changed:** the same sequence is also read under the rule of this row (no refinement) and must give B CHANGE BETWEEN IMAGES, NOT REFINED; the input that fails it: the same read with refinement taken as run |
| 13 | Amendment 4, H3; amendment 5 § II, a failed H3 | H3 on the ends at 96 | **Changed:** H3 also runs on the end of PB300-144 at place 1 (plan time $\varphi = 1.3 \times 10^{-7}$, $\nu = 1.4 \times 10^{-6}$, amendment 4 § III (2)); not met, the row runs and its record carries "step from products not controlled" |
| 14 | New | the subsample print | **Added:** below |
| 15 | Amendment 3 § IV, part a; amendment 4 § I; amendment 5 row 24 | the word on method 1's final path, refined images included | **Unchanged:** one word on this row, at $k_u$ of its 12 images; printed beside it the $\ell$ between images $k_u - 1$ and $k_u$ over the path's length $L$, $h_{\min}$ on both images, and $\rho_t$ at $k_u$ (§ 3 (g) defines it only on a read with a closure). What 12 images resolve: § IV |
| 16 | Amendment 3 § IV, test 3 | the floor 0.2 | **Unchanged** |
| 17 | Amendment 3 § IV, part b; amendment 5 rows 27 and 29 | one word per pair of K at 96 | **Changed:** under tests 1 and 2 of the fit rule, at 96 the pair 300 and 500 has a word only if PATH500-96 runs, and the other pairs take their words from the test order of amendment 3 § IV as written: a pair with no path row reads NOT SCORED, NOT RUN (500 and 1000 when PATH500-96 is trimmed), a pair with path rows at one K NOT SCORED, ONE K. Under test 3, amendment 5 row 27 applies as written, and PATH1000-96 can give the pairs with K = 1000 their words. At 144 there is one K, every pair reads NOT SCORED, ONE K, and the row prints $\rho_t$ at $k_u$ in spacings and lattice units, with LATTICE-LIMITED below one spacing and "the prediction of a $K^{-1/4}$ ratio is untested at $N$ = 144 (one K)" beside it. No ratio across grids is defined or read |
| 18 | § 6 (f), tests 9 and 10; § 4 | the gate of 1.25 spacings at $k_u$; "the same $k_u$ within one image" | **Unchanged**; one image is on mean 23/11 of the 24-image spacing in $\ell$, and with the climbing image held the two sides of it differ (§ IV) |
| 19 | § 6, "The number of the task"; amendment 5 row 14 | | **Unchanged** and inert: no reported row; two grids at K = 300, both prints |
| 20 | Amendment 5 § I, "No path row at $N$ = 144 runs", its set and "The estimate"; row 5; § II, the places, the projection and the trim | | **Replaced** by § II under tests 1 and 2 of the fit rule; as written under test 3 |
| 21 | Amendment 5 rows 26 and 34; § VI | "no path row starts from an end at 144" | **Changed:** the reads on the end of PB300-144 in amendment 4 § I are the reachability of part a on this row's image 0 (§ IV); they stay plan-time prints |
| 22 | Amendment 5 § II, how a path row ends; failed controls | | **Changed:** for this row the table of § V; for every path row, a worker that ends without returning its images during method 1 ends the row ABNORMAL (§ V), while in the refinement of a row at 96 every sub-string of which it held images is discarded (a worker can hold images of two), each counting in its round, as amendment 5 § II states for a sub-string that does not converge, and method 1's CONVERGED path and its word stand; the losses after method 1 and in a timing unit follow § V; a failed P1 (a12) gives this row CUT, not run, "P1 (a12) not met", and touches no other row |
| 23 | Amendment 4 § III (8); amendment 5 row 31 | the rows HE at 144 | **Not computed**, unchanged: START NOT AT MINIMUM on this row has no Hessian print beside it |
| 24 | Amendment 4 § III (10) | the power estimate of a path row | **Unchanged**, on this row's image 0 |
| 25 | § 6 (c), method 2 | | **Not computed**, unchanged |
| 26 | § 9, XE6 and XE8 | | **Unchanged**, on every path row that runs, this one included |
| 27 | § 11, research body; amendment 5 row 38 | | **Changed:** `m5_64_path.py` gains the mode of 12 images without refinement (subdivisions 8 and 16, the word of row 5), P1 (a12) and the subsample print |
| 28 | Amendment 5 § V, "The grid with the larger cores"; § VI, "the path rows at $N$ = 144" | | **Changed:** the row at K = 300, $N$ = 144 runs in this reduced form when it fits; its full form (24 images, refinement, method 2) and the rows at K = 500 and 1000 on 144 stay in M5.67 |
| 29 | Amendment 5 § V, "No read of how ... change with the grid" | "one grid" | **Changed:** at K = 300 the two grids are printed side by side with the subsample print, with no word; at K = 500 and 1000, one grid, unchanged |
| 30 | Amendment 5 § II, parallel shape | "the up to 18 images of a round's sub-strings" | **Changed:** the up to 30 images of a round (five sub-strings of 6, amendment 5 § I) |
| 31 | § 12, memory rule; amendment 5 § II, "about 5.0 GB with 24 images and at most about 12.7 GB" | one read counted | **Changed, every path row:** the rule counts every read running at once, and the count of reads at once follows from the ceiling fixed at the go by equation (13) (§ V); at 96 with all 11 workers reading, about 15 GB with 24 images and 23 GB with 84 images held |
| 32 | Amendment 5 § IV, GAP CLOSURE, PRINT, "needs 1.71 (K = 300) to 2.31 (K = 1000) times the design radius" | the gate without the reader's steps | **Changed:** the lowest passing read is 1.289 spacings, 1.76 to 2.39 times the design radius; the word stays reachable and not expected at 96 |

**Control P1 (a12)** (§ 7: three tries; not met, no read from the instrument it guards):

| Control | Input | Known Answer And Threshold | The Input That Fails It | It Guards |
| --- | --- | --- | --- | --- |
| P1 (a12) | the toy of § 7: method 1 at 12 images from $(0, 0)$ to the second minimum, by § 6 (b) with rows 2 and 3; the action at subdivisions 8 and 16 | CONVERGED; $\Delta E$ at the climbing image within $10^{-6}$ relative of 0.053245, that image within $10^{-4}$ of $r$ = 0.43361; the least separation of adjacent images at least 0.5 of their mean; $S$ at 16 within $2 \times 10^{-3}$ relative of $S_x$ = 0.158944; the difference of 8 and 16 printed (plan time: CONVERGED; $\Delta E$ to $2 \times 10^{-16}$; the climbing image at 0.43361; least separation 0.961 of the mean; $S$ at 16 0.158841, $6.5 \times 10^{-4}$ low; at 8 0.158720; difference $7.6 \times 10^{-4}$) | no climbing image: $\Delta E$ $2.1 \times 10^{-2}$ low (the image nearest the saddle sits at $r$ = 0.393); the standard reset that row 3 replaces: CAPPED, no image moved, the same $\Delta E$; the reset that row 2 replaces: converged on the saddle through a fold, least separation 0.030 of the mean; the factor 2 removed: $S$ 0.1123 | PATH300-144-12 |

The bars are the plan's choices: $2 \times 10^{-3}$ is three times the plan-time error of $S$ at 16; $10^{-6}$ on $\Delta E$ lies between the plan-time $2 \times 10^{-16}$ and the failing $2.1 \times 10^{-2}$; 0.5 on the least separation lies between the correct paths (0.961 to 0.988) and the folds (0.030, 0.085). With the climbing image held the spacing is not equal on its two sides (0.1445 before it and 0.1260 after it at 12 images, mean 0.1310), which the bar allows. The toy's path is straight, so the control does not test the chord of row 9.

**The subsample print** (no word; one process, after PATH300-96 ends and before PATH300-144-12 starts). Refinement does not move method 1's 24 images, so PATH300-96 keeps them. On them, the 12 images of index $\mathrm{round}(23 j / 11)$, $j$ = 0 to 11 (0, 2, 4, 6, 8, 10, 13, 15, 17, 19, 21, 23): the first of them with a closure, the five changes, $\rho_{ii}$ and $\rho_t$ there, the count of images with a closure, and the action of the 12-image chord path at subdivisions 8 and 16 (evaluations only, about 260 at 96 nodes; no relaxation). Printed in one table beside the same reads of PATH300-96 and of PATH300-144-12. PATH300-96 against its subsample differs by the image count and the refinement on one grid and one path; the subsample against PATH300-144-12 differs by the grid only to the extent that both 12-image paths sample one path, which nothing tests. **No word is given**: none could be reached two-sided. The subsample need not hold the climbing image, so its highest image is printed as such, not as a barrier. Not computed when PATH300-96 holds no method 1 path (cut before method 1 ended).

### IV. Which words PATH300-144-12 can reach

**The geometry of record at 144, K = 300.** The design half-gap radius is 1.10 spacings (§ 4). The one closure of record on this grid and K, the static descent S300-144 of stage S, read $\rho_t$ = 1.70 spacings at its onset (1.55 times design), then 1.48, 1.15 and 1.38 at the next three reads; its first narrow slip came one read after its first closure. These are descents from the seed, not paths: they set the scale, not the word. **What 12 images resolve:** the images are on mean $L / 11$ apart in $\ell$ (9.1 percent of the path's length $L$, against 4.3 percent at 24 images); with the climbing image held the two sides differ (on the toy at 12 images 0.1445 before it and 0.1260 after it, mean 0.1310). $k_u$ is the first image with a closure, up to one spacing past the onset, so the reads at $k_u$ are those of the closure where an image falls, not at its onset. A closure interval under about a fifth of $L$, which the plan would have refined at 24 images, holds at most two or three images here, and one under $L / 11$ can hold none. $L$ is not known before the run; the record prints it, and the closure interval of PATH300-96 in $\ell$ and over its own $L$ beside it. No rule uses either.

| Word | An Outcome Of This Row That Reaches It | In The Geometry Of Record |
| --- | --- | --- |
| CUT | the fit rule, the wall cap, or a failed P1 (a), P1 (a12) or P2 | rules of § II |
| NOT CONVERGED | method 1 at 4000, STALLED, ABNORMAL, a worker without a result | P5 sets it from end values |
| START NOT AT MINIMUM | a dip below $E_0$ before the highest image beyond $10^{-8} \lvert E_0 \rvert$ | possible: the end is not stationary, and no Hessian print runs at 144 |
| B CHANGE BETWEEN IMAGES, NOT REFINED | B changes between adjacent images with no signal read | a closure interval with no image in it; reached by P5 (row 12 of § III) |
| ORDER NOT READ | the first slip signal and the first closure on one image | two events one read apart in S300-144 can fall on one image |
| LATTICE SLIP | a slip signal first | reached by P5 |
| CLOSURE AFTER EXIT | the first closure past the exit | reached by P5 |
| UNRESOLVED CLOSURE, PRINT | a closure first, $\rho_t \lt 1.25 h$ at $k_u$ | the design core, 1.10, is below the gate; S300-144 read 1.15 two reads after its onset |
| GAP CLOSURE, PRINT | a closure first, $\rho_t \ge 1.25 h$ at $k_u$, with the conditions of test 10 | needs a read of 1.289 spacings (the reader's steps), 1.17 times the design core, below the onset read of record (1.55 times): **reachable, and not excluded** by the record, unlike at 96 (1.76 times) |

**Part a of OW64-2 (reading (ii)) on this row's image 0** (the end of PB300-144, amendment 4 § I): MET is reached by a relaxed straight core ($\rho_{ii}$ = 1.041), by a point closure of one spacing in the vacuum region centred off the nodes (4.81 to 4.88) and by one at the core's least gap of three spacings (1.31); NOT MET by the vacuum-region point closure centred on a node (0.84 to 0.98) and by core closures of one and two spacings (0.041, 0.50). Both words are reachable, set by the size and place of the closing core and, on 12 images, by where the first closure image falls. The NOT SCORED words follow the path words above; BARRIER BELOW FLOOR needs $E(k_u) - E_0 \lt 0.2$.

**Part b on this row.** One K at 144: only the NOT SCORED words can be reached, by construction (row 17 of § III). The printed $\rho_t$ can read one spacing or more: the design core is 1.10 spacings, and by C8 a read of one spacing needs a true half-gap radius of about 1.01 to 1.12 spacings on a line or a ring.

**Named.** Part b cannot give a scored word at 144, and is not a test there. The subsample print and the side-by-side print of the two grids give no word. The labels of the rows HE and the words of the rows at 96 are unchanged with their reachability (amendment 4 § III (6), amendment 5 § IV).

### V. The row as a machine job

**Parallel shape.** One coordinator and 10 workers, one movable image each, the climbing image among them: every image costs two evaluations per iteration, so the workers are balanced and an iteration waits on no one. 11 of the 12 slots; the twelfth stays empty, since no unit of the queue runs beside a path row (§ 12, amendment 4 § III (9)). Eleven workers would not shorten an iteration (one worker still holds one whole image), and splitting one image's evaluation between workers is new code the plan does not have. The reads every 10 iterations are made by the workers on their own images, as many at once as equation (13) allows (below); the two fixed images are read once. One thread per process.

**Memory.** § 12 and amendment 5 § II counted one read (the Hopf reader's $1152 N^3$ bytes), while each worker reads its own images. With $P$ images held, $w$ workers and $r$ reads running at once, the rule of § 12 is $8 \cdot 6 N^3 (3 P + 2 w) + 1152 \ r N^3$ bytes. **The rule, every path row and both timing units:** with $C$ the memory ceiling fixed at the go (a parameter of the go), the count of reads at once is the largest that keeps the row's peak within $C$, for method 1 and for the refinement apart:

```math
r = \min \Big( w , \Big\lfloor \frac{C - 8 \cdot 6 N^3 (3 P + 2 w)}{1152 N^3} \Big\rfloor \Big) \qquad (13)
```

A row with $r \lt 1$ for method 1 or for its refinement (its peak with one read passes $C$) reads CUT at the trim, "does not fit the memory ceiling", and the fit rule runs on the rest: without PATH300-144-12, test 3 applies as if it were trimmed; without the rows at 96 (all share one peak), each of them reads CUT so, $P_4$ and $P_5$ drop their terms, place 3 and the subsample print are empty, and test 3, if reached, leaves amendment 5's rows at 96 cut the same way. The counts, by (13) (peaks in GB, $C$ in GB):

| Row Or Part | Peak With One Read | Each Further Read Adds | $C$ = 12 | 16 | 24 | 32 | 48 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PATH300-144-12, and timing unit (b): $N$ = 144, $P$ = 12, $w$ = 10 | 11.5 | 3.4 | 1 | 2 | 4 | 6 | 10 |
| A row at 96, method 1, and timing unit (a): $P$ = 24, $w$ = 11 | 5.0 | 1.0 | 7 | 11 | 11 | 11 | 11 |
| A row at 96, refinement with every image of two rounds held: $P$ = 84, $w$ = 11 | 12.7 | 1.0 | CUT | 4 | 11 | 11 | 11 |

With all reads at once the row at 144 would need 42 GB. **What the count costs:** with $r$ below the number of workers the reads run in waves; they are $4.8 \times 10^3$ of the row's $8.5 \times 10^4$ node-evaluations per node at 144, so at most about 6 percent of its wall per extra wave, and the timing units, run with the same counts, carry it into $c_{96}$ and $c_{144}$ (§ II). The rows HE and a path row never run beside each other (amendment 4 § III (9)).

**How PATH300-144-12 ends** (every way; none needs a human decision mid-run):

| End | Rule | Word And Prints |
| --- | --- | --- |
| Trimmed at launch | not started | CUT, "trimmed at launch"; OW64-2 part a NOT SCORED, NOT RUN |
| P1 (a), P1 (a12) or P2 not met | not started; no trimmed row is restored | CUT, not run, the control named; part a NOT SCORED, NOT RUN |
| Method 1 CONVERGED | the 12 images are the final path; the triggers of § 6 (d) read and printed, nothing refined | the word of § 6 (f) with test 5 of § III row 5; the records of § 6 (e); the action at 16 |
| Method 1 CAPPED (4000), STALLED or ABNORMAL | the next unit starts | NOT CONVERGED, with its end word, $\Delta E$, $S$, $k_q$, $k_u$ and the B reads |
| A worker ends without returning its image during method 1 (every path row) | the row ends; the last complete iteration saved; no relaunch | ABNORMAL, so NOT CONVERGED |
| The same during the refinement of a row at 96 | every sub-string of which it held images is discarded (it can hold images of two), each counting in its round (amendment 5 § II) | method 1's CONVERGED path and its word stand |
| A worker lost after method 1 ended (the reads of the final path, the action; every path row) | its reads are redone once by the coordinator; a second loss ends the row | the end word stands; a path word that needs a missing read is withheld (no label); the missing prints are marked "not read, worker lost" |
| A worker lost in a timing unit | that unit failed | (b): CUT, "timing unit failed", test 3; (a): the go does not start (§ II) |
| Timing unit (b) failed | not started | CUT, "timing unit failed"; test 3 of the fit rule |
| Cut by the wall cap | the state saved | CUT |

### VI. What this set shows that amendment 5's did not, and what it gives up

| Item | Amendment 5's Set | This Queue | Filed |
| --- | --- | --- | --- |
| A path from an end whose design core is at or above one spacing | none (0.54 to 0.73 at 96) | PATH300-144-12 (1.10), when it fits | |
| Part a on that core | none | one word, read where an image falls | |
| GAP CLOSURE, PRINT | reachable, not expected (1.76 times design at 96 with the reader's steps) | reachable at 1.17 times design | |
| One K on two grids | none | K = 300 at 96 and 144, side by side with the subsample print, no word | |
| Paths at K = 500 and 1000, $N$ = 96 | 500 planned, 1000 on a condition | 500 on a condition, the first trimmed; 1000 not in this queue, only under the fallback (test 3) | [M5.67](m5_67_task_details.md) |
| Part b as words of pairs | up to three pairs at 96, LATTICE-LIMITED expected | the pair 300 and 500 at 96 only with PATH500-96; the author's pair 500 and 1000 read only under the fallback; none at 144 | M5.67 |
| Refinement at the larger core | not applicable | not run: the closure interval under-sampled, the words that needed refinement replaced | M5.67 (the full row) |
| The action at 144 | none | the action of a 12-image chord path, not comparable with a 24-image action except through the subsample print | M5.67 (the full row) |
| The Hessian at 144 | none | none | M5.67 |
| HE1000-96 | its end was image 0 of PATH1000-96 | runs unchanged; no path starts from its end | |

### VII. What was known, faults, deviations, not computed, open to the author

**Known when this was written:** the plan, amendments 1 to 5, the records of stages S and S2, the author's answer of 2026-12-05, and the probe of § III. Nothing of the path stage had run and no script of it existed. **Not blind:** the row was named by the author, and its form (12 images, no refinement) is the author's; it was not blind to the design table of § 4, the onset read of S300-144 (1.70 spacings), the plan-time reads of amendment 4 on the end of PB300-144 (the power estimate, H3, the point closures among which the one that reads NOT MET), or the cost units of § 12. The bars of P1 (a12) and the subdivisions of row 8 were fixed after the toy probe was read; the toy is not an object the plan scores.

**Faults this amendment answers.**

| Fault | Rule Here |
| --- | --- |
| Amendment 5 removed the grid with the larger cores on cost alone | the row at 144 in the reduced form the author named, priced, and queued by a fit rule fixed before the launch (§ II) |
| The words of refinement would read on a row that never refines as if refinement had failed | B CHANGE BETWEEN IMAGES, NOT REFINED and UNDER-SAMPLED, NOT REFINED (§ III rows 5, 6) |
| P1 (a) could pass with no image moved, and covered 24 and 32 images only | CONVERGED and the saddle added; P1 (a12) (§ III rows 10, 11) |
| § 6 (b) was silent on the climbing image under the reset, and FIRE's standard reset froze on the toy's exact symmetry | rows 2 and 3 of § III, every path row |
| The quadrature of 4 and 8 sub-points is not settled at 12 images on the toy | 8 and 16 (§ III row 8) |
| The products of the power estimate at 144 had no control | H3 on the end of PB300-144 (§ III row 13) |
| Amendment 5 had no rule for a worker that ends without a result | ABNORMAL during method 1, a discarded sub-string in refinement (§ V) |
| § 12 and amendment 5 sized a path row's memory with one read, while every worker reads its own images | the rule counts the reads at once, with a limit (§ V) |

**Why PATH500-96 cannot cost the row at 144 anything.** It enters only when $P_5$, which holds the row at 144 at its cap, is within 48 hours; it is the first unit trimmed and the last to run, so the wall cap reaches it before the row at 144.

**Deviations.** None at the plan.

**Audit (2026-12-05).** This amendment was audited in a fresh context with its own toy code before it was frozen: no blocker; five major findings (the memory of a path row under reads running at once, at 144 and at 96; the projection's count of the rows HE under a low memory ceiling; the status of PATH1000-96 under the fallback; the end rule of a lost worker during refinement; no rule for a failed timing unit) and eleven minor ones (arithmetic, the unequal spacing beside a held climbing image, the steps of the reader at the gate, a read defined only on images with a closure, sentences of amendment 5 not listed, the status of the subsample print under the fallback, a reason for the reset rule that the toy did not reproduce as stated, and wording). All were folded, and the toy was rerun with the two faults of rows 2 and 3 apart. A second pass by the same auditor checked the folds and found one major finding (a limit on the reads at once fixed against a number instead of the ceiling fixed at the go) and five minor ones (the memory column of M5.67, a failed first timing unit, the audit's own read at 24 images misreported, the steps of the reader, the losses of a worker after method 1 and in a timing unit); all were folded, without a further pass.

**Not computed.** Refinement and method 2 on PATH300-144-12; the row at K = 300, $N$ = 144 in its full form, the rows at K = 500 and 1000 on 144, and PATH1000-96 where it does not run (all in [M5.67](m5_67_task_details.md)); PATH500-96 where the fit rule trims it; the subsample print under test 3; the rows HE at 144; part b at 144 and any ratio across grids; any word comparing the two grids; the chord of a curved path on a toy; any probe on a lattice field for this amendment; and everything amendments 4 and 5 list.

**Open to the author.** Nothing has to be asked before the go. For the results post of the path stage: (1) the edge case of § II, the row at 144 fitting only without PATH300-96; default: the author's words, "If it does not fit, run your set." (2) PATH500-96 runs after the row at 144 when the go holds both; default: as fixed, the first unit trimmed. (3) "resolved": by the plan's gate the row is a print (§ I), and its first closure image can lie about an eleventh of the path past the onset (§ IV); default: reported as a print, with the reads of both images beside the word.

**Note of 2026-12-07 (appended; no sentence above is changed).** The author answered the three points of § VII on 2026-12-07, before any row of the stage ran, and each default stands: [the record](m5_64_task_details.md), its section on the author's answer of that day.

## PLAN AMENDMENT 7 (2026-12-07; two known answers of the path-word controls corrected after their first try, before any path row)

> Adopted by the maintainers on 2026-12-07, before any path row started. Audited in a fresh context before it was adopted: no blocker; three major findings (the reason given for the profile of fact 8 was inverted; the definition of met let a wrong robust read pass; met said nothing of the failing inputs) and seven minor, all folded; a second pass by the same auditor on the folds found one major (a sentence that claimed the pinned numbers test a robust read that ignores the nodes, which they do not) and three minor, all folded; the last folds were not audited again.

This amendment was written during the go of the path stage, after the path-side controls of place 1 (P1 (a), P1 (a12), P2, P4, P5, history (3) of A2, C9) had their first try and before any path row started; H2 and H3 on the end of PB300-144 had been met at their first try, and H1 was running. It corrects one known answer of control P5 and one of history (3) of A2, both on the Gaussian core, where the plan's expected word contradicts test 10 of § 6 (f) as written (§§ I to III). **It changes no rule of any row:** § 6 (f), § 3 and every threshold stand as they are; the correction is to what two synthetic sequences are expected to read. It is **not blind** to the first tries of P5 and of history (3), which are reads of synthetic fields through the readers; no path row and no row HE had started when it was written. It also records, with no change of rule, what else the first tries of the path-side controls showed (§ IV). Every other sentence of §§ 1 to 13 and of amendments 1 to 6 stands.

### I. What the first try read

Controls P5 and history (3) of A2 ran once each on the task's script, at $N$ = 96, with the sequences of § 7 and of amendment 1 A2 (control ids `P5` and `A2-H3`; the result files are local, their numbers are in the findings).

| Sequence | Profile | Expected By The Plan | Read At Try 1 |
| --- | --- | --- | --- |
| GAP CLOSURE (the seed melted at true $2.5 h$, then unwound) | fact 8 | GAP CLOSURE | GAP CLOSURE |
| the same | Gaussian | GAP CLOSURE | no label (test 11) |
| history (3): that sequence with the resolved ring from image 1 | fact 8 | GAP CLOSURE narrow, LATTICE SLIP wide | as expected |
| the same | Gaussian | GAP CLOSURE narrow, LATTICE SLIP wide | no label narrow, LATTICE SLIP wide |
| every other sequence of P5 (UNRESOLVED CLOSURE, LATTICE SLIP, CLOSURE AFTER EXIT, START NOT AT MINIMUM, B CHANGE UNRESOLVED, NOT CONVERGED, and B CHANGE BETWEEN IMAGES, NOT REFINED of amendment 6), both profiles where the plan gives both | | each its word | each its word |
| history (4), the thin ring | both | LATTICE SLIP under both reads | as expected |

On both Gaussian sequences the first image with a top-gap closure at the threshold of § 3 (a) is image 2, by closed nodes; the first image with a closure at the robustness threshold is image 4, by plaquettes of class J or K, which the robustness read counts as the first read does (for P5 from the run's log; for history (3) inferred from its stored reads, which show the plaquettes from image 4 on, and stored as such only by the second try); the closure interval is images 2 to 7. The read of $\rho_t$ at image 2 is 2.32 spacings on P5's sequence (the run's log; the file of that try stores no reads per image) and 2.011 on history (3) (its try file), both above the gate of test 9. The two clauses of test 10 on B hold (B reads 1 on image 1, the last image before the closure, and 0 on image 8, the first after the closure interval). The clause "the same $k_u$ within one image ... at the robustness thresholds" does not, so test 10 is not met and test 11 gives no label. No defect of the script was found, and the controls were not run again unchanged (§ 7).

### II. The rule as written gives no label on that field

The Gaussian core of these sequences scales both gaps by $p(d) = 1 - 2^{-(d / 2.5 h)^2}$, $d$ the distance from the centre: a true half-gap radius of $2.5 h$. On the even grid the centre lies between nodes, so the nearest nodes are at $d = \frac{\sqrt 3}{2} h$, and the least top gap at a node of the fully melted core is

```math
h_{\min} = s_{12} \ p \Big( \frac{\sqrt 3}{2} h \Big) = 0.6 \ \Big( 1 - 2^{-0.12} \Big) = 0.0479
```

on P5's sequence (0.0497 on history (3), where the ring is present; the audit of this amendment), which lies between the closure threshold $0.1 \ s_{12} = 0.06$ and the robustness threshold $0.05 \ s_{12} = 0.03$ of § 3 (a). A core of this shape and size, centred between nodes, has nodes closed at the first threshold and none at the second at every image where it is only melted; the robust read sees its first closure two images later, when the unwinding makes plaquettes of class J or K. Test 10 asks for the same $k_u$ within one image at both thresholds, so by the rule as written the word is withheld; no other reading of that clause gives the word, since a robust closure is always a closure and the two first images differ by two (the audit of this amendment). **Why the profile of fact 8 reads GAP CLOSURE:** it is nearly linear at its axis (§ 3 (d)), not quadratic as the Gaussian is, so at the same true radius its gap at the nearest nodes is 0.1115 (the audit of this amendment, from the stored line core of stage S), above both thresholds: no node closes at either. Its closure is first read at image 4, through plaquettes of class J or K during the unwinding, at both thresholds alike, so the two first images agree. The word is thus reached on fact 8 through a plaquette closure, and on no sequence of P5 or of the histories does a node close at the robustness threshold (§ IV).

**The fault is in the plan's known answer, not in the rule or the script.** § 7 expected GAP CLOSURE on both profiles, and amendment 1 A2 expected it under the narrow read of history (3) on both. Neither sequence had been run when those sentences were written (the path controls were deferred to this go, deviation D1 of the records of stages S and S2), and the arithmetic above was not done.

### III. The correction

| Section | Old Known Answer | New Known Answer |
| --- | --- | --- |
| § 7, P5, the GAP CLOSURE sequence on the Gaussian | GAP CLOSURE | no label by test 11, with all of: tests 1 to 9 not met; both B clauses of test 10 met; $k_u$ = 2, by closed nodes at the threshold 0.06; the first image with a robust closure 4; the least top gap at a node on image 2 within $10^{-3}$ of 0.0479 |
| Amendment 1 A2, history (3) on the Gaussian, narrow read | GAP CLOSURE | the same, with the least node gap within $10^{-3}$ of 0.0497 |
| the same, wide read | LATTICE SLIP | unchanged |
| every other known answer of P5, of history (3) and of history (4) | | unchanged |

**Met** means that every sequence reads its known answer of this table and of § 7, the two corrected ones with every clause of their row: a no label reached through another test, with a B clause of test 10 not met, with another $k_u$ or first robust image, or with a least node gap outside its bar, is not the known answer. The numbers pin one side of the robust read: with a node threshold at or above 0.0479 it would give the first robust image 2, not 4. They do not test the other side: a robust read that ignored the nodes, or used a lower threshold, returns the same values, since no node of these sequences closes at 0.03 (§ IV). That side of the robust read is controlled by no sequence of the plan, and the least node gap at $k_u$ is printed on every path row so that the read can be recomputed from the stored images. Both controls take their second try with this table; between the tries the only changes of the script are the table of expected answers and the stored reads per image (closure at both thresholds, the least node gap, B, both slip counts, $\rho_t$). **The failing inputs** are unchanged and are recorded beside `met`, which is set from the known answers alone: the gate on the equivalent-volume radius and the read with refinement taken as run fail as the plan says; the reversed order rule is the deviation of § IV. The words of § 6 (f) are given on the path rows only if P5 and history (3) are both met: amendment 5 § II names P5, and place 1 of the queue runs it as "P5 with history (3) of A2", the histories P5 gained by amendment 1.

**What was not done, and why.** The Gaussian was not moved onto a node, widened or deepened, and no twin grid was added to P5: changing an input until the expected word appears would fit the control to its answer. The robustness clause was not loosened: it is a rule of the rows.

### IV. What the same tries show, with no change of rule

| Fact | Where It Stands |
| --- | --- |
| The reach of GAP CLOSURE through the readers is shown on the profile of fact 8 only, and there through a plaquette closure: on no sequence of P5 or of the histories does a node close at the robustness threshold, so the word's reach through a node closure that is robust on the same image is not shown. A closure whose least node gap at $k_u$ lies between 0.03 and 0.06, and which closes at 0.03 more than one image later, reads no label, whatever its $\rho_t$. So a no label by test 11 on a path row is printed with $k_u$, the first image with a robust closure, $\rho_t$ and the least node gap at $k_u$, and the findings say which clause of test 10 withheld the word | a limit of GAP CLOSURE on every path row; UNRESOLVED CLOSURE (test 9, the closure word the record makes likely at 96) is tested before test 10 and does not use the robustness read |
| P5's failing input "the order of § 3 (f) reversed" changes no word of P5's own sequences: none of them has a slip signal and a closure on different images. It changes words on histories (3) and (4): on the profile of fact 8, the wide word of (3) and both words of (4) become GAP CLOSURE; on the Gaussian, the wide word of (3) and both words of (4) become no label, and the narrow word of (3) stays no label | a deviation, logged: the order rule is shown able to fail through the histories P5 gained by amendment 1, not through P5's own sequences, and not through the narrow word of history (3) on the Gaussian |
| P4, the quadrature on the linear path from the seed to the vacuum at $N$ = 48 with 6 images, read 4 against 8 at $1.46 \times 10^{-3}$ and 8 against 16 at $1.26 \times 10^{-3}$, above the $10^{-3}$ of § 6 (a): QUADRATURE NOT SETTLED on that path | P4 is a print (amendment 5 § II) and withholds nothing; the rule of § 6 (a) prints the same flag on a row where it applies |
| In P1 (a12), the failing input "the standard reset that row 3 replaces" failed with no image moved, as amendment 6 says, and ended STALLED, not CAPPED: the script has the STALLED test of § 6 (b), which the plan-time code did not | a deviation, logged |
| In the print of P1 (a) at 32 images, the reset that moves the climbing image ended CAPPED with a least separation of 1.000 of the mean and no fold, where the plan-time code read a fold (0.085, amendment 6 § III row 10); at 12 images the fold appears as P1 (a12) states (0.030) | a deviation, logged; amendment 6 § III row 2 already states that this outcome depends on the implementation |

### V. What was known, deviations, not computed, open to the author

**Known when this was written:** the plan and amendments 1 to 6; the author's confirmation of 2026-12-07; the two timing units (wall times and counts only) and the fit rule's outcome (test 1 of amendment 6 § II: every place of the queue runs); the first try of the seven path-side controls of place 1, and of H2 and of H3 on the end of PB300-144 (both met). **Not blind:** to those tries, P5 and history (3) included. **Not known:** any Hessian product, path, image or read of a row.

**Deviations.** The second try of P5 and of history (3) runs under a known answer corrected after the first try; § 7 allows only a defect of the script to change between tries, and this amendment is the dated change of the plan that makes the exception. The exception covers three changes of the script and no other: the two corrected answers, the reads stored per image, and the checks that compare the pinned values of § III.

**Not computed.** P5 or history (3) on an odd grid or with a core centred on a node; any change of the robustness thresholds; the reach of GAP CLOSURE on a Gaussian core.

**Open to the author.** Nothing has to be asked before the rows. For the results post: the correction and its reason; that the robustness clause can withhold GAP CLOSURE on a core of 2.5 spacings whose profile is steep at its centre, so that word carries the limit of § IV.

**Note of 2026-12-08 (appended; no sentence above is changed).** On the order of the events of this amendment, as the run's files show it: the amendment was written before the rows HE started; it was adopted and made public after the rows HE had started and before any of them had ended; the second tries of P5 and of history (3) followed its publication, while the rows HE were running; the first path row started after the rows HE had ended. The sentence of its opening paragraph, "no path row and no row HE had started when it was written", refers to its writing. Neither control guards the rows HE (H1 and H2 do, and were met at their first try). The record of the run is [`m5_64_path_findings.md`](m5_64_path_findings.md).
