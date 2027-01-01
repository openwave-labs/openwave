# M12.3 · Free 3D persistence of a unit texture

**Scope**: Free evolution of a prepared classical unit texture on periodic 18³ and 24³ boxes at unit spacing, sampled every 0.5 through times 36 and 48 respectively. The experiment leaves formation, indefinite stability, a continuum limit and an electron interpretation open.

## 1. Dynamics and preparation

Use the [registered plan](../tasks/m12_3_task_details.md) and [TorPhy v2](../m12_theory_canonical.md). A dual site carries a unit quaternion $`U_i`$ and a tangent momentum $`P_i`$. A primal link carries a phase $`\theta_e`$ and field $`E_e`$. Write $`d_a=U_i\cdot U_{i+a}`$ for each of the six directed neighbors and let $`C`$ denote oriented face circulation. The constants are $`q=1/2`$, $`J=S=4`$, $`\alpha=1/16`$ and $`\kappa=1`$.

```math
Z_a=\frac{2(2d_a+1)(U_{i+a}-d_aU_i)}{3(2d_a-1)(d_a+1)},\qquad
W_f=\exp(i(C\theta)_f)\prod_{e\in f}\sqrt{1-(E_e/S)^2}.
```

```math
\begin{aligned}
V_i&=\alpha\left(\frac14\sum_a |Z_a|^2+
2\sum_{\{a,b\},\ a\perp b}|Z_a\wedge Z_b|^2\right),\\
T_i&=|P_i|^2/(2\alpha),\qquad
H=\sum_i(V_i+T_i)+J\sum_f(1-\mathrm{Re}\,W_f).
\end{aligned}
```

The area sum counts twelve unordered pairs per site. The signed density $`B_i`$ integrates the unit three-sphere volume form divided by $`2\pi^2`$ over the normalized affine interpolant of the dual cube, averaging four triangulations. For outward divergence $`D`$, the constraint is $`G=DE/q-(B-N/n^3)`$. Fix $`N=1`$ before the charged runs and $`N=0`$ for F. The symmetric step is $`V_{h/2}W_{h/2}T_hW_{h/2}V_{h/2}`$. The tangent kick, implicit link midpoint and chord update include the current and both geometric reactions in canonical sections 4 to 5. There is no drive, damping, projection onto a spatial symmetry or Gauss cleaning.

The [two equilibria and kick formulas](../tasks/m12_3_task_details.md#3-fixed-preparations) supply the initial data. C-R applies a radial direction and C-A breaks reflection symmetry. Each adds $`0.02H_*`$ to the rest energy, split between the link cost and momentum. F puts that same increment into a degree-zero great-circle packet starting in the vacuum. It tests spreading at equal added energy. Total energies differ. F cannot single out a stabilizer. The [design log](../tasks/m12_3_design_log.md) explains how earlier observations informed the scales, boxes, times, stabilizer and tests.

## 2. Observables and decision

Assign one eighth of each incident star and its kinetic cost, and one quarter of each incident face cost, to the primal site. Denote the resulting density by $`h_i`$. At every global maximum of that frame's $`h_i`$, take closed balls $`D_R`$ in Euclidean minimum-image distance. Keep the least favorable value for each bound, with independent centers at the two step sizes.

```math
B_R=\sum_{i\in D_R}B_i,\qquad
A_R=\frac{\sum_{i\in D_R}|B_i|}{\sum_i|B_i|},\qquad
H_R=\frac{\sum_{i\in D_R}h_i}{H},\qquad
R_p(w)=\min\left\{R:\sum_{i\in D_R}w_i\ge (p/100)\sum_i w_i\right\}.
```

Here $`w`$ is absolute charge or energy. Whole shells determine the radii. The [archived profiles](https://github.com/fiedorowiczsz-eng/torus-physics/blob/07a593a9322e85ab76a21c11094677c82b94c75b/openwave/m12_3_results/observations.json) also carry R90, signed charge and energy centroid offsets and the energy RMS distance from each center. A cut of $`E/q`$ corrected for the fixed uniform compensator checks each signed ball sum. Exact preimage counts on both rays and four triangulations check degree. In F, the initial H5 uses the fixed origin and the later peak scans all centers.

The numerical gates cover all 14 runs. Both free and both magnetic controls must pass. Eligibility at launch, the complete record and step agreement take precedence over a physical loss. A post-launch miss in the same inequality at the same time at both steps would give FAIL in an otherwise valid suite. A remaining one-sided miss would give INVALID. The [registration review](https://github.com/openwave-labs/openwave/pull/869#pullrequestreview-6576154138) explains why the edge certificate already rules out a charge half radius below 2. The upper half-energy radius bound repeats H7. The degree alone cannot establish persistence of a localized energy core.

## 3. Equation-to-code map

All links in the table point to the [frozen revision](https://github.com/fiedorowiczsz-eng/torus-physics/commit/34a0142595295b6cef38762e62ab3faedf780d79). The numerical implementation is external to this column. The small [in-platform check](../scripts/m12_3_reproduce.py) reduces the saved shell profiles independently.

| Calculation | Function and pinned lines |
| --- | --- |
| Face product, star, momentum and site weights | [measure_m12_3.py:152 to 187, face_energy and energy_map](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/measure_m12_3.py#L152-L187) |
| Rest state and finite kicks | [prepare_m12_3.py:38 to 172, stationarity, check_start and construct](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/prepare_m12_3.py#L38-L172) |
| Potential, field and kinetic steps | [solver_v2.cpp:374 to 628, Vstep, Wstep, Tstep and step](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/solver_v2.cpp#L374-L628) |
| Chart, Bloch and divergence | [measure_m12_3.py:121 to 149, divergence and chart](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/measure_m12_3.py#L121-L149) |
| Degree, integrated B and fixed sector | [measure_m12_3.py:245 to 422, degree, charges and fields](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/measure_m12_3.py#L245-L422) |
| Shells, radii, centroids, cuts and F scan | [measure_m12_3.py:424 to 514, offsets, radial and peaks](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/measure_m12_3.py#L424-L514) |
| Windows, maps and drift | [reader_m12_3.py:99 to 295, check_window, compare_maps and read_run](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/reader_m12_3.py#L99-L295) |
| Step differences and magnetic reference | [reader_m12_3.py:296 to 405, compare_steps, independent_step, magnetic_readout and evaluate](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/reader_m12_3.py#L296-L405) |
| Priorities, controls and formal score | [verdict_m12_3.py:9 to 135, checked_magnetic, free_check, decision and score](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/verdict_m12_3.py#L9-L135) |

## 4. Registered results

**PASS**. All eight primary trajectories stayed within every registered bound at all 680 saved frames. There were zero confirmed losses, zero isolated misses and zero step disagreements. The 14 scheduled runs recorded 54,604 steps, 774 frames and no retries. The request is for full review of [row 4, Particle stability](../../../../../MODELS.md#torphy-m12). The maintainers assign the mark.

The [row's test](../../../../../MODELS.md#simplest-test-per-criterion) asks whether the particle state persists in free evolution. The proposed particle is the localized, positive-degree texture. Its initial localization, the quadratic and quartic costs and the perturbations are inputs. Persistence of a finite core with excess energy after each perturbation, and on increasing the box, is measured by the same fixed balls and radii on both sides. The vacuum has zero energy. The table covers the two kicks and both time steps, including launch.

| Side | Time window | Primary frames | Total excess energy | Least H5 | Least H7 | Charge R50 | Energy R50 |
| --- | --- | ---: | --- | ---: | ---: | --- | --- |
| 18 | 0 to 36 | 292 | 24.429664 to 24.429673 | 0.542827 | 0.779928 | 3.742 to 4.123 | 4.123 to 4.583 |
| 24 | 0 to 48 | 388 | 22.840851 to 22.840857 | 0.473028 | 0.709542 | 4.123 to 4.583 | 4.359 to 5.099 |

The five fraction minima occurred together on C-A, side 24, h = 0.01 at t = 14. Even there the radius-five ball retained 47.30% of the energy. The larger box starts with a wider rest profile (half-energy radius 5.00 versus 4.47). These two fixed-spacing volumes do not settle the large-box behavior.

| Observable | Extremum | Registered gate | Maximum absolute step difference |
| --- | ---: | ---: | ---: |
| B5 | 0.582326 | ≥ 0.45 | 3.6961e-6 |
| A5 | 0.579022 | ≥ 0.43 | 3.9117e-6 |
| B7 | 0.859190 | ≥ 0.60 | 1.5386e-6 |
| H5 | 0.473028 | ≥ 0.35 | 3.4529e-6 |
| H7 | 0.709542 | ≥ 0.50 | 1.5418e-6 |
| Charge R50 | 3.742 to 4.583 | 2 to 7 | 0 |
| Energy R50 | 4.123 to 5.099 | 2 to 7 | 0 |

Across 340 paired times the limits were 0.02 for fractions and 0.5 for radii. The largest fraction difference was A5 on C-R, side 18, at t = 33.5. The signed fine-minus-coarse value was -3.91168e-6. At h = 0.01 and 0.005 the largest primary relative energy drifts were 3.43826e-7 and 8.59490e-8. See the [per-run table](https://github.com/fiedorowiczsz-eng/torus-physics/tree/07a593a9322e85ab76a21c11094677c82b94c75b/openwave/m12_3_results#one-collection), [all frames](https://github.com/fiedorowiczsz-eng/torus-physics/blob/07a593a9322e85ab76a21c11094677c82b94c75b/openwave/m12_3_results/frames.csv) and [signed comparisons](https://github.com/fiedorowiczsz-eng/torus-physics/blob/07a593a9322e85ab76a21c11094677c82b94c75b/openwave/m12_3_results/comparisons.csv).

| Control or check | Side 18 | Side 24 | Gate |
| --- | ---: | ---: | --- |
| F initial H5 at origin | 0.948659 | 0.976206 | ≥ 0.75 |
| F minimum peak H5, second half | 0.105193 at t = 9 | 0.055955 at t = 12 | < 0.35 at least once |
| F frames below threshold in window | 19/19 | 25/25 | ≥ 1 |
| Ordinary first-step reference error | 1.11e-16 | 1.11e-16 | ≤ 1e-11 |
| Ordinary magnetic impulse | 1.9561e-7 | 1.6884e-7 | > 0 |
| Omitted magnetic impulse | 0 | 0 | = 0 |
| Momentum difference, omission vs ordinary | 3.9110e-7 | 3.3758e-7 | > 1e-10 |
| Omitted momentum vs full reference | 3.9110e-7 | 3.3758e-7 | > 1e-11 |

The reference order gap was 1.0842e-19 (limit 1e-12). Across all runs, maximum Gauss, Bloch and sector residuals were 5.272e-16, 6.662e-16 and 4.441e-16 against 1e-10, 1e-11 and 1e-9. All 6,192 degree checks agreed. The minimum edge cosine was 0.910600 (required above 0.8660254). **F_24 at t = 2** gave the closest energy drift, 9.6115914e-6 against 1e-5, leaving 3.88% of the limit. The omission changed the momentum while preserving Gauss within tolerance.

## 5. Inspection and dated deviations

1. Inspect the [energy and charge module](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/measure_m12_3.py) at the frozen source.
2. Check out the [results commit](https://github.com/fiedorowiczsz-eng/torus-physics/commit/07a593a9322e85ab76a21c11094677c82b94c75b) in the author's repository, tag [openwave-m12-3-results](https://github.com/fiedorowiczsz-eng/torus-physics/tree/openwave-m12-3-results). Its [result inventory](https://github.com/fiedorowiczsz-eng/torus-physics/blob/07a593a9322e85ab76a21c11094677c82b94c75b/openwave/m12_3_results/RESULTS_SHA256SUMS) has SHA-256 `1fc7c1f9c9ab4c2a4892d59380c24da5a6e07abb012d9d99c3f2ae7e51ac5bcb`.
3. From the OpenWave root run `python3 -IB openwave/xperiments/m12_torphy/research/scripts/m12_3_reproduce.py PATH_TO_m12_3_results`. Give the script the checked-out results directory. It verifies the pinned files, recomputes fractions and half radii from complete shells and checks the pairs, drift, degree counts and control readouts. It uses the reader's saved shells, F peaks and reference values. It cannot certify raw states or access history.
4. For a full read, use the [reconstruction commands](https://github.com/fiedorowiczsz-eng/torus-physics/tree/07a593a9322e85ab76a21c11094677c82b94c75b/openwave/m12_3_results#verify-the-record-without-evolution) and [14 raw output archives](https://github.com/fiedorowiczsz-eng/torus-physics/releases/tag/openwave-m12-3-results). The commit pins their individual archive hashes and all 1,580 file hashes. Each ZIP holds one output directory outside Git. Only the reviewed copy receives the receipt. No evolution is required.

| Artifact | SHA-256 |
| --- | --- |
| [Registration](https://github.com/fiedorowiczsz-eng/torus-physics/blob/07a593a9322e85ab76a21c11094677c82b94c75b/openwave/m12_3_results/registration.md.txt) | `c8fdde43b03e6812f56c0857c9e240f70d617174aa7f3c159a7efd22ebdedd7b` |
| [Author release](https://github.com/fiedorowiczsz-eng/torus-physics/blob/07a593a9322e85ab76a21c11094677c82b94c75b/openwave/m12_3_results/release.json) | `5e03a57f3cdeb5d3a880fc594671e46dfc2c0b00d0b5dd3cd4d9e1a9f0548e7f` |
| [Execution log](https://github.com/fiedorowiczsz-eng/torus-physics/blob/07a593a9322e85ab76a21c11094677c82b94c75b/openwave/m12_3_results/execution.jsonl) | `c9fcf12d410593c6d970e255a5220494a3b326888fec7cf8eddf0dd080d6e77e` |
| [Closure](https://github.com/fiedorowiczsz-eng/torus-physics/blob/07a593a9322e85ab76a21c11094677c82b94c75b/openwave/m12_3_results/closed.json) | `5599d0eedd41b29e015ef8f1a9de13e12021d6bde8829ec1b7274f53fa9b27bf` |
| [Reviewer receipt](https://github.com/fiedorowiczsz-eng/torus-physics/blob/07a593a9322e85ab76a21c11094677c82b94c75b/openwave/m12_3_results/review.json) | `774fc5c53d31cdde508de2d35a43291f1656b68e8d44dfa3e1b7d5f7efbacd31` |
| [Formal output](https://github.com/fiedorowiczsz-eng/torus-physics/blob/07a593a9322e85ab76a21c11094677c82b94c75b/openwave/m12_3_results/verdict.json) | `624baf03603edb42fd706e31033c07b2aed044409d5abe65def3a6cb3fe362c1` |

**2026-12-31 UTC.** [Registration #869](https://github.com/openwave-labs/openwave/pull/869) merged at 16:10:55. The author released the runs at 16:32:00 and supplied the digest separately at 16:41:23. Two preliminary power checks needed a parsing correction. The first screen session ended before the collection lock, as detailed below. Collection ran once from 16:42:09 to 18:37:19. The independent reading finished at 19:15:33 and the formal score at 20:21:31. No input, schedule, threshold or recorded state changed. The [public edition](https://github.com/fiedorowiczsz-eng/torus-physics/tree/07a593a9322e85ab76a21c11094677c82b94c75b/openwave/m12_3_results#dated-deviations-and-public-copies) records the metadata redactions.

## Independent audit scope and path

OpenAI Codex (GPT-6.3 Astra) served as the author-side AI reviewer in a separate session from the collection operator, on the same Mac. The reviewer knew the preliminary outcome. This was an unblinded author-side audit under [sections 4 to 5 of the registration review](https://github.com/openwave-labs/openwave/pull/869#pullrequestreview-6576154138). The maintainers decide row 4.

**Provenance.** The reviewer retrieved [the merged registration](https://github.com/openwave-labs/openwave/blob/0fafaf2f099eeed987e8bd2195c2f46e35c79a3d/openwave/xperiments/m12_torphy/research/tasks/m12_3_task_details.md), checked the maintainer edit `14ab05a` and the review, resolved `openwave-m12-v2-freeze` to [`34a01425`](https://github.com/fiedorowiczsz-eng/torus-physics/tree/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2), and compared the page, the source manifest and all 23 files byte for byte. The author's explicit post-merge release and separate digest-only message were read directly in the conversation and matched against the receipt and release bytes. The review covered the build log, retained executable hash, 28 execution entries, 14 receipts and output fingerprints, 54,604 scheduled steps, the preflight, single-attempt lock, closure and postcheck. All 1,580 original files were hashed, copied without hard links, compared byte for byte and checked again after scoring. Only the working copy received the review receipt.

**Independent measurements.** Separate Python/NumPy code, with a small C accelerator for tetrahedral quadrature, processed **774/774 binary frames**. It recomputed energy by tangent Gram products and clock losses, signed charge at both registered quadrature orders, fixed-sector Gauss, Bloch, chart and edge tests, energy maxima, radial profiles, flux cuts and all localization scores. Exact determinant signs gave 5,504 degree results on the charged states. The free plane excluded both rays exactly for the remaining 688 results. The reviewer also checked all 24,115,320 edges with integer arithmetic and cross-checked 546 sites across 106 critical frames using a separate NumPy simplex integral. Static stationarity was checked on the two rest files only.

The audit reconciled all 774 frame rows and **340/340** paired rows against the observations, checked the signed fine-minus-coarse differences including B5 and B7, and applied the registered precedence. Numerical limits cover every arm. Localization gates cover the eight primary runs and the launch of each one-step copy. Each charged frame uses its own independently measured maxima. F uses the fixed origin and an all-center scan. An ineligible launch or an interrupted run invalidates the suite, with no retry. There were no confirmed losses, isolated misses or step disagreements.

**Exceptions and limits.** At 16:41:40 UTC on 31 December 2026 the first screen session, 49726, was already dead. The recorded listing showed only the registration and release files in the record and no orchestration log, lock, collector streams or execution log. The launcher writes the lock before starting the collector, which logs each start before invoking the solver. The subsequent environment probe, lock at 16:42:09 UTC and first logged arm at 16:42:30 UTC support a pre-collection launcher failure. The evidence shows no interrupted arm. The exact cause is unknown. The no-early-access assessment also relies on author and operator disclosures. Local timestamps and hashes cannot exclude unreported activity on another copy or outside the retained history.

The closest drift was **9.6115914 × 10⁻⁶** in F on side 24 at t = 2 against 10⁻⁵, confirmed independently using planar angles in extended precision. An initial diagnostic using unnormalized stored coordinates exceeded the reviewer's extra 10⁻¹¹ energy comparison in 200 frames, with a maximum difference of 3.92 × 10⁻¹¹, within the registered 10⁻⁸. Evaluating the energy on unit directions, as prescribed, reduced the maximum difference to 7.11 × 10⁻¹⁵. Both checks were retained. No recorded state or threshold changed.

The reviewer checked intermediate extrema from logs and endpoints, with no replay of unobserved substeps. The magnetic check compared archived momenta, Gauss residuals and logged impulses. The full two-order first-step reference came from the pinned reader. No collection or solver run was repeated. After the audit the unchanged `verdict_m12_3.py` read the reviewed copy afresh and returned **PASS** (exit 0). This result concerns the sampled finite windows at fixed spatial spacing.

| Record binding | SHA-256 |
|---|---|
| Source inventory | `fe7b8afa7407a9bd73b3d4a4174e8ee636123f1ed09ed5f9882408220b080684` |
| Raw inventory before review | `d3461f13d407a795f7141f2781b9cbfa9e9ab50c70f9c5e82932d614d522be1f` |
| Author release | `5e03a57f3cdeb5d3a880fc594671e46dfc2c0b00d0b5dd3cd4d9e1a9f0548e7f` |
| Closure | `5599d0eedd41b29e015ef8f1a9de13e12021d6bde8829ec1b7274f53fa9b27bf` |
| Reviewer receipt | `774fc5c53d31cdde508de2d35a43291f1656b68e8d44dfa3e1b7d5f7efbacd31` |
| Formal output | `624baf03603edb42fd706e31033c07b2aed044409d5abe65def3a6cb3fe362c1` |
