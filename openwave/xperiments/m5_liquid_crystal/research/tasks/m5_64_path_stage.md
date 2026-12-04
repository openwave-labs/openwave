# M5.64, the path stage: amendment 4 of the plan

> A part of the record of [M5.64](m5_64_task_details.md), the gap-closing barrier of a B = 1 texture on the real frame. The plan, amendments 1 to 3 and the records of stages S and S2 are in the task document; section, equation, fact and control numbers that name no file refer to it. Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md).

**Why a second file.** The task document reached the number of formulas that the repository host typesets on one page (the formulas past about 1270 on a page are shown as source with an error). Amendment 4 was written into the task document on 2026-12-04 and moved here unchanged the same day, with two phrases of its opening paragraph reworded to name the task document.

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
