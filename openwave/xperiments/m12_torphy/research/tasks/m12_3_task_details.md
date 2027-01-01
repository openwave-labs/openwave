# M12.3 · Does a unit texture persist after a finite perturbation?

> **Proposed registration for row 4, Particle stability (Derrick escape).** This author-run test uses the [TorPhy v2 specification](../m12_theory_canonical.md) accepted in [#868](https://github.com/openwave-labs/openwave/pull/868). It asks for a full decision on the intrinsic lattice once evidence is available. A valid PASS supports ✅ and a valid FAIL supports ❌. INVALID carries no physical claim. The maintainers assign the score. All six starts remain reserved.

## 1. Scope and prior information

The test asks whether the proposed classical particle retains a resolved, finite-energy core under free evolution as the box grows. Spatial spacing is a physical input fixed at one. Changing $n$ tests volume. Halving the time step tests temporal error. Neither operation tests a spatial continuum limit.

The [design log](m12_3_design_log.md) records the prior evidence and the decisions it informed. The author has already explored static textures, the choice of stabilizer, moving cores, disturbances, two-grid wave tests and a neutral pair. In particular, related radial runs at sides 18 and 24 reached times 36 and 48 with roughly 2.5% added energy, a dispersed degree-zero comparison was seen on 18, and a missing magnetic impulse could escape Gauss detection. The chosen sizes, times, gates and constants reflect that information. They are design choices. No earlier trajectory qualifies as a primary result. The reserved disturbances below have only been prepared and checked at time zero. There is no claim of blinding or of a measured physical charge, electron, infinite lifetime or infinite-volume trajectory.

## 2. Freeze and release order

1. Use the candidate accepted in [the merge of #868](https://github.com/openwave-labs/openwave/commit/4fbd2d132f70513daf86af2fe1fb6bb721372e4a). All physical arms use `solver_v2.cpp`, SHA-256 `7641caddc1433788650543033de7fcb9d2f00238ca84da4905b7bd7af9ed6f98`. The sole optional fault switch is reserved for its labelled control. A subsequent wave task will use that same source revision.
2. The author repository is `fiedorowiczsz-eng/torus-physics`, directory `openwave/m12_v2/`, public commit [`34a0142595295b6cef38762e62ab3faedf780d79`](https://github.com/fiedorowiczsz-eng/torus-physics/tree/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2), tag [`openwave-m12-v2-freeze`](https://github.com/fiedorowiczsz-eng/torus-physics/tree/openwave-m12-v2-freeze). The SHA-256 of `SOURCE_SHA256SUMS` is `fe7b8afa7407a9bd73b3d4a4174e8ee636123f1ed09ed5f9882408220b080684`. It pins 23 files including all inputs, source, the [dated design log](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/m12_3_design_log.md), case construction, independent measurements, the verdict, development generators, tests, static checks and qualification receipts. See § 8 for per-file identities and commands. The artifacts declare what was previously explored and which inputs remain reserved.
3. Reserve all four charged starts, both free controls and their derivatives, refinements and omission controls. After authorization to prepare static inputs, only generation, hashing, shape, energy, degree and constraint checks are permitted before release. On any reserved input even one substage, impulse, trial update, derivative probe, replay or comparison is early access. This applies to reviewers too. Disclose it, retire the affected case, mark this suite INVALID and file any replacement through a new plan.
4. Save the merged registration text and full merge SHA. Require that merge, the checked public revision and a separate explicit author release before the first evolution. Run once per prescribed arm. Log every attempt and retain partial files. No discretionary restart, retuning, case replacement or extension of the window. The planned one-step observation copy in § 4 is a separate scheduled arm.

## 3. Fixed preparations

For $`n=18,24`$, use one pinned, centered positive-degree rest state $`(U_*,0,0,E_*)`$ each, with energy $`H_*`$, compensation $`-1/n^3`$ and $`q=1/2`$. Center the energy maximum at the origin and use the orientation in the pinned file. Require independently checked stationarity modulo gauge to $`10^{-10}`$ in the maximum norm, $`20\le H_*\le24.4`$ and the chart, degree, Gauss and initial localization checks below. Establish rest-state qualification on the non-reserved static files, before composing any kick. The primary generator reads their bytes and never minimizes a disturbed state.

For a real three-position $r$ in lattice units use

$$
g_a(r)=\exp\left[\left(\frac n{2\pi a}\right)^2\sum_{b=1}^3(\cos(2\pi r_b/n)-1)\right],\qquad
s_b(r)=\sin(2\pi r_b/n).
$$

Take $`r=i+(1/2,1/2,1/2)`$ on dual sites. Write $`\Pi=I-U_*U_*^T`$ sitewise, $`e_0,e_1,e_2,e_3`$ for the scalar-first quaternion basis, and normalize an entire array by its Euclidean norm. Use two different directions per box

- **C-R** uses $p=g_{3.6}(r)\Pi e_0$.
- **C-A** uses $p=g_{3.6}(r)[(1+0.35s_1-0.21s_2)\Pi e_0+0.23s_3\Pi e_1+0.17s_1\Pi e_2]$. It breaks reflection symmetry and excites internal directions. Apply no symmetry projection in time.

For both arms keep $`U_*,E_*`$. At the outgoing link midpoint $`r=i+\hat a/2`$ set $`t_{ia}=(2,-3,1)_a\,g_{2.25}(r)`$, $`\Delta=0.02H_*`$ and $`\theta=\sqrt{0.4\Delta/J}\,t/\|Ct\|_2`$. With the **full** nonlinear field cost define $`\delta W=W(\theta,E_*)-W(0,E_*)`$ and $`P=\sqrt{2\alpha(\Delta-\delta W)}\,p/\|p\|_2`$. Here $`0\le\delta W\le0.2\Delta`$ by $`1-\cos x\le x^2/2`$. The impulse is nonzero and preserves the initial Gauss law. Require positive launch energy at most 25, nonzero denominators, $`|H/H_*-1.02|\le10^{-11}`$ and all launch checks. The amplitude is fixed ahead of the run.

**Free control F** on both volumes uses constant $`U=e_0`$, $`\theta=E=0`$, sector 0 and $`P=\sqrt{2\alpha\Delta}\,p/\|p\|_2`$ with $`p=(g_{1.8}-\langle g_{1.8}\rangle)e_1`$ on dual sites. This tests spreading at the same added energy. All values lie on one great circle, suppressing the area cost. This arm does not match the total charged energy or isolate a unique stabilizer.

## 4. Evolution and validation

- All four C cases use $h=0.01$ and $0.005$ from the same bytes to $T=2n$. Archive state and densities at $t=0,0.5,\ldots,2n$ with output intervals 50 and 100. F uses $h=0.01$ to $T=n$ with interval 50. No damping, clamps, symmetry reduction, external drive, phase resets, Gauss cleaning or feedback. Observe the chart at every substep. Preserve every exactly tied maximum for scoring.
- At each n repeat only the first coarse step of C-A in normal mode for an observation copy and in `--control-no-L` mode. Use interval 1. The observation copy is scheduled up front because the production cadence omits that frame. Bind it to the same executable and initial bytes. Independently compute the ordinary first step with a converged reference and require maximum component error ≤ $10^{-11}$. Require $||P_{\mathrm{omit}}-P_{\mathrm{ordinary}}||_\infty>10^{-10}$, positive ordinary magnetic impulse, zero reported omitted magnetic impulse and Gauss ≤ $10^{-10}$ in both. The intended failure is the momentum comparison to the full equations. A crash or bad Gauss is insufficient. Verify the omitted trajectory misses that same reference by more than $10^{-11}$ in P.
- At all recorded frames require complete, correctly shaped, finite primary data, the expected schedule and receipt, $||G||_\infty\le10^{-10}$ with **fixed** sector, $|\sum_i B_i-N|\le10^{-9}$, Bloch error ≤ $10^{-11}$ and $|H/H(0)-1|\le10^{-5}$. Use the engine limits for unit, tangent, step, branch, chart and convergence, including the recorded intermediate extrema. Measure the continuous Bloch coordinates reconstructed from the stored chart. The sphere check alone is algebraic.
- Recompute $B_i$ from U by independent oriented tetrahedral integration, and local $h_i$ by independent quaternion and clock products. Check both maps to $10^{-9}$ per site, total H to $10^{-8}$ absolute and the two radius sums below to $10^{-7}$ absolute. Include a quadrature order check and keep its two values. Use the independent maps to score the primary gates. At both saved resolutions the prescribed time schedule must be checked from the ordered state files and the execution record. A reader must recompute them from the states without trusting summaries. The order pair, eligibility limits and discrepancy budget are fixed in § 8.
- Compute degree separately by signed preimages in all four triangulations from the exact binary coordinates of U. For each of the two integer rays $(-113,17,29,53)$ and $(-127,-37,11,43)$ use exact determinant signs, count only strictly positive Cramer coefficients, and weight by simplex orientation and determinant sign. Require $4(u\cdot v)^2>3\|u\|^2\|v\|^2$ and $u\cdot v>0$ for every neighbour edge on the saved states. Then every cube lies in an open hemisphere, by the three-edge path bound. A separating half-space may discard a cell. Singular cases need certified ray exclusion. A boundary ambiguity or inconsistent counts is INVALID. Require degree +1 in C and 0 in F. For F the great-circle subspace excludes both rays exactly because each has nonzero components normal to that plane. Require degree zero by this exclusion or the exact sign count. A sector mismatch with a successful Gauss check requires investigation as an inconsistency. Degree is a consistency check, since the chart itself protects topology.
- Compare both C trajectories at every shared time. Require absolute differences ≤ 0.02 for each scored fraction and ≤ 0.5 lattice unit for each half radius. Use each run's own center. Keep signed differences and both estimates. Compute the maximum and minimum half radius over ties separately for the two bounds. A failed numerical or eligibility check invalidates the suite.

## 5. What constitutes a particle

At a primal site give every incident dual star and its kinetic energy weight 1/8, and each incident face weight 1/4. Use the maximum of this positive excess-energy density. Score all exactly tied maxima and keep the worst margin for each inequality. For cross-step comparisons use those same conservative extrema for each bound. Use closed balls in Euclidean minimum-image distance. $B_R$ is the signed sum inside the ball before the compensator, $A_R$ the fraction of total $|B|$ there, and $H_R$ the fraction of total excess energy. Obtain $R_{50}$ as the smallest closed radius enclosing half the positive measure, using complete shells. Check signed charge independently through the cut $\sum_{ia}(\chi_i-\chi_{i+\hat a})E_{ia}/q+N\sum_i\chi_i/n^3$, with tolerance $10^{-7}$ for each ball.

| Quantity | Required at launch and every recorded time in both C arms and boxes |
|---|---|
| Signed and absolute charge in the core | $B_5\ge0.45$, $A_5\ge0.43$, $B_7\ge0.60$ |
| Local excess energy | $H_5\ge0.35$, $H_7\ge0.50$ |
| Resolved core | $2\le R_{50}(\mathrm{abs}\,B)\le7$ and $2\le R_{50}(h_i)\le7$ |
| Degree | +1 throughout the sampled record, checked separately as specified above |

The upper half-energy radius bound is also a cross-check on $H_7$. The two lower radius bounds detect concentration at the grid scale. A uniform state puts only 515 sites in the smaller ball, at most 8.84% of either box. The two fixed radii test an inner core and a majority region. Report the full radial profiles, centroids, $R_{90}$ and global energy RMS. These are sample-time checks. No bound between frames or extrapolation to all volumes is implied.

**Why the whole-field RMS cannot be the gate.** A coarse entirely local bound suffices. For each three-edge tetrahedral path the arc midpoint of its middle edge has inner product at least $m_0=\cos(1.5\arccos 0.6)=2/(5\sqrt5)$ with all four vertices. Thus $|Y|\ge m_0$. Subtract consecutive columns in its determinant. Each chord is shorter than one, so the determinant is bounded by the product of the three chord lengths and hence by one third of the sum of their squares. The normalized volume weight per path after averaging is $1/(48\pi^2)$, with the factor $|Y|^{-4}$ in the integral. Each cube edge occurs six times among the 24 paths. Each edge contributes at least $\alpha/16$ times its squared chord to the cell because $|Z|\ge2\sin(\gamma/2)$ at separation angle $\gamma$. Consequently $|B_i|\le C_0 h_i$ with $C_0=2/(3\pi^2\alpha m_0^4)<3456$. For $1\le R\le n/8$, either the energy outside a ball is at least $1/(4C_0)$ or the charge outside each enclosing cube of radii $R,\ldots,2R-1$ is below $1/4$ in absolute sum. The compensator occupies less than $1/8$ of the box in each cube. Gauss then forces flux at least $|q|/2$ in modulus on each disjoint cut. For $b_f=\sum_{e\in f}(E_e/S)^2/4$, AM-GM gives $\prod r_e\le(1-b_f)^2$, so the face cost is at least $Jb_f=\sum_{e\in f}E_e^2/16$. Four incident faces with weight one quarter give each exterior endpoint at least $E_e^2/16$ per crossing edge. Cauchy on $6(2r+1)^2$ edges and Jensen over the radii give

$$
H_{\rm outside}(R)\ge\min\left(\frac{1}{4C_0},\frac{q^2}{3456R}\right)=\frac{1}{13824R}
$$

for integer R around a primal center at $q=1/2$ and $|N|=1$. At $R=\lfloor n/8\rfloor$ the normalized second moment is at least $R/(13824 H)$, hence $\mathrm{RMS}_H=\Omega(\sqrt n)$ for bounded H. This is a lower bound with exact constraints. No theorem fixes the numerical thresholds in this protocol.

## 6. Verdict matrix and controls

For F use the **fixed origin** and a separate maximum-over-centers scan. Require initial $H_5(0)\ge0.75$ at the origin and at least one sampled time in $[n/2,n]$ with $\max_c H_5(c)<0.35$ across all primal centers in each volume. F is a discrimination control. Its zero charge makes the charged fractions inapplicable.

Apply the first matching rule to the entire suite. Report all individual outcomes even when an earlier rule decides the suite.

1. **INVALID** if an input is ineligible, an authorization or evidence item is absent, any early access occurs, a run is incomplete, any numerical, audit, degree or control requirement fails, or the two step sizes disagree beyond § 4. Preserve all partial outcomes.
2. **FAIL** if otherwise valid and at least one post-launch inequality in the first three rows of § 5 fails on both time steps for the same case, inequality and physical frame. This falsifies the finite-window claim even if other arms survive. It supports a request for a documented negative on this candidate. An unconfirmed additional miss cannot erase a confirmed one.
3. **INVALID** if there is any remaining unconfirmed miss, including misses at disjoint times on the two step sizes.
4. **PASS** if otherwise valid and every primary inequality holds for all cases, frames and steps. Request full row-4 review on the evidence. A threshold equality passes its inclusive bound.

Only maintainers assign a cell. A chart stop is a numerical limitation under this contract, reported separately even if suggestive of collapse. A completed, converged spreading event can fail the test without changing integer degree. Keep both categorical and raw results.

## 7. Cost, submission and deviations

The proposed schedule uses 50,400 primary, 4,200 free and four one-step control or observation steps. Earlier single-thread measurements of approximately 0.06 and 0.15 s per step suggest about 1.8 CPU hours for evolution. Budget four CPU hours for the main runs and 4 GiB for states and intermediate products, with separate time for independent reading and review. The encoded paired state and density cost $128n^3$ bytes per frame. The tested compiler and small-grid timings are in § 8. The 14 recorded arms have 774 frames, requiring 1,028,920,320 bytes for binary states and maps. A budget stop has no physical verdict.

Deliver the raw inputs, outputs, schedule, digests, exact commands, environment, compiler flags, failure log, independent reader, control traces, audit and machine verdict at immutable public commits. The separate results submission carries a method note, a small headline reproducer and links, including an adverse or INVALID record. File an explicit dated deviations log. No post-observation threshold changes or silent replacement of an arm.

### Deviations log

| Stage | Record | Consequence |
|---|---|---|
| 2026-12-31, before filing | Earlier work disclosed in § 1. Only rest files were differentiated. Six reserved arrays were prepared and checked at time zero. | No reserved time update. Append dated changes and deviations here. |
| 2026-12-31, development | Reader v0 rejected a legitimate zero volume order in a planar control. A subsequent test harness edit needed an import fix. | Corrected and tested on disjoint small data. No change to the solver, eligibility limits or physical thresholds. |
| 2026-12-31, results (row added by the maintainers at the merge of [#874](https://github.com/openwave-labs/openwave/pull/874)) | The dated deviations of the collection are recorded by the author in the [method note](../findings/m12_3_method_note.md#5-inspection-and-dated-deviations) and its audit section: a first launch session that ended before the collection, two power checks with a parsing fix, an extra diagnostic of the author-side reviewer, and redacted public copies of some metadata. | One collection, no arm repeated or replaced. Registered verdict PASS. The [maintainer review](../findings/m12_3_maintainer_review.md) says how the record was read. Of the sentence of § 1 that the chosen constants reflect the earlier runs, the author said on the pull request, on 2027-01-01: "Section 1 was too broad. The runs informed retention of the model and helped me choose test settings such as the 2% kicks and localization gates." The registration text stays the page at commit `0fafaf2f`. |

## 8. Frozen inventory and qualification record

### Static access and independent measurements

The two known equilibria were recovered from symmetry-reduced stationary profiles, expanded on the full dual grid and paired with their static constrained electric fields. The supplied bytes define the states. Verification requires no symmetry reduction or optimization. For the zero-phase rest files only, compute $g=\partial_E W$ and its periodic longitudinal projection $D^T(DD^T)^+Dg$. Require a sup residual below $10^{-10}$ in that projection, curl, harmonic means and the tangent gradient $\Pi(\nabla V+q(-j)^Tg)$. Both momenta and phase are exactly zero. The measured tangent residuals were below $8.0\times10^{-15}$. The energies were 23.9506511071 and 22.3929912048. The static report records all eight degree counts and the initial gates separately per state. These figures are preparation checks.

The reader computes signed charge independently on the 24 oriented paths through a dual cube. Use two opposite edge fractions $t,w$ and the split $s$, with barycentric coordinates $(st,s(1-t),(1-s)w,(1-s)(1-w))$ and normalized weight $6s(1-s)$. Use Legendre orders $(k+1,k,k)$ in $(s,t,w)$. Let $\rho$ bound $T=1-|Y|^2$. The reader takes the smaller of three quarters of the maximum pair defect $1-u_i\cdot u_j$ and one minus the squared minimum projection onto the normalized middle-edge midpoint, padded by $2\times10^{-14}$. Both are upper bounds for normalized vertices in exact arithmetic. The first uses $1-\sum_i\lambda_i^2\le3/4$, the second the positive projection on the cell. Expanding $(1-T)^{-2}$ about $\rho/2$ gives the selection test

$$
2(k+1)(\rho/(2-\rho))^k/(1-\rho)^2\le \epsilon.
$$

Powers through $k-1$ are exact under the paired rule in real arithmetic. Pick the first order in 2 to 10, 12, 14, 16, 20, 24, 28, 32, 36 separately at $\epsilon=2\times10^{-8}$ and $3\times10^{-13}$. If neither a sufficient order nor an exact exclusion is available, mark the record INVALID. Require map agreement through $10^{-9}$ per site and $10^{-7}$ in total signed charge and both ball sums. Keep both signed totals, local worst difference, both signed ball sums and maximum orders. Use the higher order for scores. An exactly planar texture in the specified free sector has zero determinants. The engine can report order zero only with this plane, zero charge map and sector zero in this suite. False zero orders are rejected. The estimates are numerical checks with a real-arithmetic truncation argument.

For the omission control, repeat the independent reference with two extra quadrature nodes along each integrated coordinate. The ordinary orders for time, segment and triangle are 6, 10 and 12. Require agreement of the two evaluations to $10^{-12}$ and use the higher orders in the comparisons of § 4. This reference is evaluated only after authorized collection of the initial observation. It is forbidden on all reserved inputs before release.

### Rehearsal commands

Use one thread per numerical library. The preparation command may target a fresh directory only. Compare its launch digests to the inventory. Different libraries may affect final bits, so retain the pinned input files for all physical arms.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
shasum -a 256 -c SOURCE_SHA256SUMS
clang++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wpedantic solver_v2.cpp -o solver_v2
python3 -B prepare_m12_3.py ../static-check
python3 -B development_m12_3.py ./solver_v2 ../development
python3 -B test_m12_3.py ../development > ../test-report.json
```

Qualification used Apple clang 14.0.3 on x86_64 macOS, Python 3.12.13 and NumPy 2.4.4. The local binary SHA-256 was `2a31003431c287d191e66c9627f9b86469a43db77f6987c5b60ce17f3ec3831d`. A separate binary digest is recorded with each future release. One CLI call on a static 12³ flat gauge took 0.736 s including cold startup. Its one-step window between density writes took 11.54 ms including final diagnostics. The nine-step interval took 74.34 ms. The raw cold-start wall-time difference is negative and unusable as a kernel estimate. No throughput guarantee for the larger moving textures follows.

The development fixture exercised 16 steps on sides 8 and 12. The [56 development checks](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/qualification.json) cover both decision signs, the precedence of numerical invalidity, step comparisons, a confirmed miss despite an isolated miss elsewhere, both controls, wrong degree, missing completion, bad receipt, false volume order, and non-finite bytes in inputs, outputs and density maps. The matrix uses synthetic cases. Two equal-energy static maps at fixed degree test physical observables on opposite sides of the localization decision. They do not form an evolved trajectory. The two planar maps used to test the free cutoff are likewise independent. These controls demonstrate decision reachability on development data. They cannot establish that the specific prospective controls will succeed.

### Release and evidence

The [pinned README](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/README.md#reserved-procedure-after-public-registration) specifies the commands and release schema. The independent review procedure described there, including the review receipt, is proposed for maintainer review in this registration. The candidate merge did not approve that procedure. The collector accepts a new record containing only the merged task bytes and an explicit authorization tied to the source manifest, executable, merge and author commits. The author supplies the authorization digest independently. Preserve each attempt and each closed record, and retain every error. Reviewers verify identities, the external decision, a separate audit and the absence of early access. Claims in a JSON file cannot authenticate those facts on their own. The reader recomputes physical scores from state files, compares the independent measurements with the mandatory output maps and checks all 14 schedules. The signed differences are fine minus coarse. The verdict command reads the raw record again and requires the review receipt. Its exit codes are 0, 1 and 2 for PASS, FAIL and INVALID respectively.

### Artifact digests

| File relative to the candidate directory | SHA-256 |
|---|---|
| `README.md` | `b11672b3fa2266822c33dfba5181f4334a16a0a450348b971a8d4bcf6149e34c` |
| `development_m12_3.py` | `09ab31ab071f76729c3baa1868a21ec273ec48bfc34ca678f69d0d8450c69682` |
| `inputs/C-A_18.bin` | `e68dc6278d330194ed5fc51ae809922537bd1d5ae27d44f9df8e81083da0cdee` |
| `inputs/C-A_24.bin` | `250ffa5ffe3a9ec9c2189909cb94c34f8e9b2f9dd7ab74f9613b81e61d28f784` |
| `inputs/C-R_18.bin` | `01c9b0d8051cc794a99112c22371db4e5d363d78be1b7bf2007b59b0063660d7` |
| `inputs/C-R_24.bin` | `4e2e2451bd8e5557e9aa3fe01c5df03e4f638fb5fa4e040672d21735d056f13b` |
| `inputs/F_18.bin` | `0519df6ca59f27d806988c8e5b707fa922296ba2989e43a8b7725cba4494dfd1` |
| `inputs/F_24.bin` | `9a7c594b12ee607ff3d39bc4170f3fa587520a1e52f2217b2cbc074c8b13aded` |
| `inputs/static.json` | `d571475755135e2471d1667ae628587834cb9109874a6de1457e998684e810d8` |
| `m12_3_design_log.md` | `48b65d844f04088fd47757688263a06fa83d8251f3151d03226953db08ec8d34` |
| `measure_m12_3.py` | `260570824b95ddbfd401ea343b03c128eea77642ebc04c9bbcd8ad48b4088123` |
| `prepare_m12_3.py` | `78c89d8685d7b413e176a3ffb30a6299018bdf75ad6e399727972bd293db8faf` |
| `qualification.json` | `ee42db683027e0e040cf391d1f46c01165b93e2fd5db26de55e6d245ae0adc92` |
| `reader_m12_3.py` | `de4032dec5c1bbeb90269dd19d7096a92f2a714266bd974047560cadafe54382` |
| `record_m12_3.py` | `d98d76c120d1e87e55fa91ff4a85d4b00ffa2b938d6e11cc1df6ae6f88920c52` |
| `reference.py` | `bf1826dc437fc99994aa0661229ad6c1c170aa23b506029fac7c70ac4d7bfef2` |
| `rest_18.bin` | `994ff5da3893fd65e9cada617cdafcf7b615b4718f58065249d35e340121840c` |
| `rest_24.bin` | `49ba5ef9d95af072b0b077c401d41802c33cd60e33d17114787786766614cdae` |
| `smoke.py` | `3b890954d4908a3bcc6bb3c80f1c6f1b42c2e98c713d149aadf0cfbc260c86ea` |
| `solver_v2.cpp` | `7641caddc1433788650543033de7fcb9d2f00238ca84da4905b7bd7af9ed6f98` |
| `test_m12_3.py` | `792631ac3bb92c59f064018ea4f8ec109f26a53a86c6abada02259bf69ad918c` |
| `torphy.py` | `c719ee3a82e976d9b2db6529c050edec8781d287904527d32d58572e9213e814` |
| `verdict_m12_3.py` | `4bd024380f18696f0f18010067754cb70cf941b926742c7178666938146df6be` |

**Proposed row for the column roadmap**

| TaskID | Title | Description | Gated By |
|---|---|---|---|
| 🚧 [M12.3](../m12_roadmap.md#backlog) | Free 3D persistence of a unit texture | Two box sizes, finite kicks, step refinement, dispersal and magnetic controls. Row 4 requested for review. | Accepted v2 candidate and pinned public inputs |
