# M12.2 independent second audit

**30 December 2026 · Author-side review of the retained C4/C5 record**

**Scope**: This audit checks the retained comparisons, transitions and decisions in M12.2 on the author's machine. It makes no claim of independent laboratory replication.

This is the [second auditor's report](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/audit/second/REPORT.md) with links and equation layout adapted for OpenWave. The first-person account belongs to the separate AI auditor. Its [18 dispositions](../data/m12_2_claims.json) refer to files in the [audit directory](https://github.com/fiedorowiczsz-eng/torus-physics/tree/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/audit/second). The shell commands below start in the [evidence root](https://github.com/fiedorowiczsz-eng/torus-physics/tree/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results) described in the [method note](m12_2_method_note.md).

| §7 scope | Numerical verdict | Candidate misses | Invalidating reasons | Unresolved ratios |
|---|---|---:|---:|---:|
| C4 | PASS | 0 | 0 | 0 |
| C5 | PASS | 0 | 0 | 0 |
| C4 and C5 | PASS | 0 | 0 | 0 |

I found no missing required numerical measurement, failed control or decision disagreement. The largest candidate–R12 discrepancy over ordinary histories was **4.345343457975089e-15** at C5, 24 steps, final snapshot, matter index `[4,1,6,1]`. The limit was 3e-11. The most useful counterexample was BS. Each altered kick missed its target by at least 0.0263, yet both endpoints passed the ordinary comparison. Stage measurements are essential here.

The determinations below concern these bytes and the registered finite steps on two periodic unit grids through T = 0.15. No primary arm, reference, trajectory or auxiliary eigen calculation was rerun. No code from the trial or original source was imported or executed. This is a separate AI-assisted audit on the same machine and numerical stack. It cannot establish independent laboratory replication, a performance advantage, a physical mechanism, particle binding, a continuum limit, vacuum propagation, the origin of electromagnetism or an asymptotic order theorem. This review leaves publication, task closure and model tables untouched.

## Disclosure and record boundary

**The first coarse P was observed before merge on both cases.** On 30 December the maintainers reported computing A − E/80, the change in A, initial H and N, plaquettes, force, proposed B impulse and half that impulse. Two independent agents repeated that check. The maintainers reported no application of B, hopping or on-site stage and no candidate, reference or comparison on C4 or C5. The author's pre-merge reply treated only that observation as input qualification. The approving review accepted this reading. Both cases, integer bytes, schedules and thresholds remained fixed. There was no blinding. This exception gives no permission for earlier access to any later stage.

The archived approval is dated 17:10:27 UTC and the recorded merge 17:10:31 UTC. The access log records an author release conditional on merge. The first 11 log entries hash to the value in the local anchor at 17:15:52.708162 UTC, before assessment began at 17:16:02.389093 UTC. I verified the sequence through event 10, including 14 hash-linked entries, four driver receipts and ten inner job records with start, end, stdout, stderr and exit status. All ten recorded jobs and all four outer commands exited zero with empty stderr. The archive documents one collection and one assessment. The log and locally stored hashes cannot establish that no undocumented attempt or access occurred. I checked the archived evidence offline without querying any remote service.

The governing documents are [the accepted task](../tasks/m12_2_task_details.md), [disclosure](m12_2_disclosure.md), [review excerpts](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/admission/github.json), [access record](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/logs/access.jsonl), [anchor](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/logs/independent-anchor.json) and [storage contract](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/work/m12-primary/trial/FORMAT.md). The [author’s commitments in #861](https://github.com/openwave-labs/openwave/pull/861#issuecomment-8227417881) informed this audit of disclosure, priority and the separate author-side review.

| Binding | Identifier |
|---|---|
| Accepted OpenWave revision | `5e5c23d4d697e767cf010f5477dbec1f5c84fae6` |
| Solver revision | `34e981366ec986c23cc4b737028957258147e8a0` |
| Solver SHA-256 | `03e3c3e3960c145cf9680c9c591ec9220e4a1c80fbdaca44fb6fb20b048bd75b` |
| Primary inventory SHA-256 | `5389b8af43bfd014cf79e4684c3630b62d93ecaf8551b9068ee8810278b35c3c` |
| Handoff SHA-256 | `1f9bdaf18406224748071138f94a84106d29ced4ed63f31711ad8fc2b7fe7bf3` |
| Assessment manifest SHA-256 | `0f5084bc8828a19b28b6d56c8eae047891a81915398985a019252c43091c518a` |

## Independent derivation

I fixed the equations, schedule and thresholds from the task. I read the sealed arrays, input bytes, metadata, source inventory and observation diffs. The [first derivation](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/audit/second/derived.json) and [its receipt](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/audit/second/derivation-receipt.json) were frozen before opening the analysis reports. The [comparison](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/audit/second/comparison.json) records the subsequent reconciliation and additional attacks. Neither calculation uses D results in a primary decision.

I verified the archived 29-file source tree, 57 staged files, 28 collection job files, 22 candidate assets including two execution records, 12 reference assets and 29 assessment assets. I checked each retained NPZ filename, internal member set, scalar metadata, declared shape, finite values, little-endian dtype and C layout. The 15 diffs match the actual variants. Removing the observation calls restores each underlying source. I checked entry, both direct before/after B records, stage order, axis order, first altered stage and component, logged changed lines and axes, trace exits, ordinary first-step bytes and endpoint digests. Source and logs support this path, without independently observing the historical process.

| Case | Grid | NPZ | Arrays | Numeric entries | Text entries | Total entries |
|---|---|---:|---:|---:|---:|---:|
| C4 | 4 × 5 × 6 | 16 | 237 | 357145 | 179 | 357324 |
| C5 | 5 × 6 × 7 | 16 | 237 | 624805 | 179 | 624984 |
| Sum | | 32 | 474 | 981950 | 358 | 982308 |

Each case has four forward families of 7 + 13 + 25 = 45 snapshots, three single returns, and 13 first-step traces including entry and 11 exits. Across the pair this gives 360 forward states and 286 retained stage transitions. All 18 paired z, A and E history arrays for R12 and R16 are byte-identical across the six levels. The degrees share a method and this equality does not bound the true error.

I independently decoded every C input word and verified electric numerators through all periodic backward differences and the terminal constant on each ring. This fixes each prefix uniquely. The integer Gauss identity holds at all 330 sites. I used the fixed background from integers, direct periodic spatial differences, complex modulus without phase alignment, unreduced real potentials and real reductions with math.fsum. Peak locations are zero based. Vector and history indices include the final component and leading time index when present.

## Eligibility and measured limits

Tables are rounded for display. Decisions use the original binary64 values. The activity columns give minima over the required peaks, including both P stages, all six axis visits and both components at each of seven matter stages. The force column uses the archived signed b, independently checked against spatial differences.

| Case | H₀ | N₀ | Initial Gauss | Amplitude | Gradient | Plaquette | Force | P shift | Axis ΔE | Matter Δz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C4 | 93.86119406004609 | 10.5361328125 | 1.38778e-17 | 0.320408 | 1.8125 | 1.37263 | 3.55737 | 0.00143651 | 0.00060307 | 0.000704009 |
| C5 | 158.1595743185595 | 17.76171875 | 2.08167e-17 | 0.342505 | 1.875 | 1.40877 | 3.47139 | 0.00151614 | 0.00079161 | 0.000799668 |

Both initial Gauss values are below 2e-13. Both components exceed 1e-2. Each gauge gradient, plaquette orientation and force axis exceeds 1e-3. Every required stage change exceeds 1e-6. Reference norm drift peaks at 2.22045e-16 for each case under the archived summation. The corresponding Gauss peaks are 8.60423e-16 and 7.84095e-16. The reference degree gap is zero at every saved time.

| Case | Steps | First | Stages | B1 error | B2 error | Track | Return | Gauge start | Gauge | Gauss | Norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C4 | 6 | 3.1429e-16 | 3.1429e-16 | 1.3878e-17 | 2.0817e-17 | 1.1271e-15 | 6.5974e-16 | 5.5511e-17 | 1.3323e-15 | 1.1241e-15 | 1.5543e-15 |
| C4 | 12 | 2.6185e-16 | 2.9505e-16 | 1.2143e-17 | 1.3878e-17 | 1.5174e-15 | 7.0763e-16 | 5.5511e-17 | 1.7121e-15 | 2.1129e-15 | 2.8866e-15 |
| C4 | 24 | 2.498e-16 | 2.498e-16 | 1.0408e-17 | 1.0408e-17 | 3.4202e-15 | 5.1179e-16 | 5.5511e-17 | 2.6645e-15 | 4.538e-15 | 6.2172e-15 |
| C5 | 6 | 4.4496e-16 | 4.5183e-16 | 1.3878e-17 | 1.3878e-17 | 1.6265e-15 | 8.2523e-16 | 5.5511e-17 | 9.5827e-16 | 1.471e-15 | 3.4417e-15 |
| C5 | 12 | 3.5108e-16 | 3.5108e-16 | 1.7347e-17 | 1.3878e-17 | 2.4615e-15 | 6.4974e-16 | 5.5511e-17 | 1.3489e-15 | 2.5466e-15 | 6.4393e-15 |
| C5 | 24 | 4.2367e-16 | 4.2367e-16 | 1.4745e-17 | 1.3444e-17 | 4.3453e-15 | 7.4991e-16 | 5.5511e-17 | 2.6645e-15 | 5.2944e-15 | 1.3212e-14 |
| Strict upper bound |  | 3e-12 | 3e-12 | 3e-12 | 3e-12 | 3e-11 | 3e-12 | 2e-11 | 2e-11 | 2e-11 | 1e-11 |

The trace comparison covers all 66 clean stage exits. Each B increment comes from trace E immediately after B less trace E immediately before it. The target is h b/2 from R12. [Full peaks](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/audit/second/derived.json) include signed values and locations. For C4 the track maximum occurs at m = 24, n = 24, z[3,4,5,0]. For C5 the analogous index is z[4,1,6,1].

### Endpoint errors and refinement

| Case | Steps | d(C,R12) at T | e(C) | e(R12) | e(C) − e(R12) |
| --- | ---: | ---: | ---: | ---: | ---: |
| C4 | 6 | 1.127095112e-15 | 0.00012535215388820298 | 0.0001253521538888691 | -6.6613381e-16 |
| C4 | 12 | 1.410081584e-15 | 3.129698678905335e-05 | 3.129698678994153e-05 | -8.8817842e-16 |
| C4 | 24 | 3.420248307e-15 | 7.821684750997093e-06 | 7.82168475321754e-06 | -2.220446e-15 |
| C5 | 6 | 1.626486204e-15 | 0.00011771995871123764 | 0.0001177199587125699 | -1.3322676e-15 |
| C5 | 12 | 2.46149865e-15 | 2.9392663247307382e-05 | 2.939266324952783e-05 | -2.220446e-15 |
| C5 | 24 | 4.345343458e-15 | 7.345836247063531e-06 | 7.345836251504423e-06 | -4.4408921e-15 |

| Case | Arm | d₆ | d₁₂ | e₆/e₁₂ | e₁₂/e₂₄ | d₆/d₁₂ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C4 | C | 0.0004278682733180883 | 0.00010686000073634183 | 4.005246726565 | 4.001310176182 | 4.004007770632 |
| C4 | R12 | 0.0004278682733181993 | 0.00010686000073656388 | 4.005246726473 | 4.00131017516 | 4.004007770625 |
| C5 | C | 0.0004086009077842734 | 0.0001020387212188889 | 4.005079693553 | 4.001268508954 | 4.004371114253 |
| C5 | R12 | 0.0004086009077838848 | 0.00010203872121855584 | 4.005079693296 | 4.001268506837 | 4.004371114263 |

All six candidate pairs and all six R12 pairs resolve inside [3.5, 4.5]. Every denominator exceeds 1e-11. The smallest is over 734000 times the floor. No pair changes its decision. Only the candidate ratios determine the §7 rate outcome.

### Mutant witnesses

The six uncompensated gaps compare the required component to R12 after the full coarse step. The signed residual uses the mutant minus clean change less the prediction. For B this is −2h b and for X, Y, Z it is +2qQ from the first visit only. For BS the gaps are the two errors against K and the signed changes are relative to the clean increments, with predictions −K/2 then +K/2.

| Fault | Gap floor | C4 gap | C4 residual | C5 gap | C5 residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| B | 1e-6 | 0.2312780609 | 5.551115e-17 | 0.2106162923 | 5.551115e-17 |
| BS kick 1 | 1e-7 | 0.02890975761 | 2.081668e-17 | 0.02632703654 | 2.775558e-17 |
| BS kick 2 | 1e-7 | 0.02890975761 | 2.428613e-17 | 0.02632703654 | 2.428613e-17 |
| X | 1e-7 | 0.001206140484 | 6.499792e-17 | 0.001594645125 | 8.361909e-17 |
| Y | 1e-7 | 0.001617249483 | 1.177444e-16 | 0.001585885269 | 1.811702e-16 |
| Z | 1e-7 | 0.001726953035 | 1.606517e-16 | 0.001823239192 | 1.07336e-16 |
| S2 | 1e-8 | 0.0007184075733 | — | 0.0008369355065 | — |
| P | 1e-7 | 0.002639790342 | — | 0.002666667946 | — |

All gaps strictly exceed their floors. Required residuals are below 3e-11. Each uncompensated fault violates 3e-12 in the required component. The B mutants still have coarse-step Gauss peaks of just 2.49800e-16 and 3.46945e-16. Normalized magnetic contractions give (−1, −1) for B and (0.5, 1.5) for BS to roundoff. Clean and R12 both give (1, 1).

| Case | Signed BS change 1 | Signed BS change 2 | BS to clean | BS to R12 |
| --- | ---: | ---: | ---: | ---: |
| C4 | 0.028909757614135747 | -0.02890975761413575 | 2.7755575615628914e-17 | 3.1429149095751617e-16 |
| C5 | -0.02632703653971355 | 0.026327036539713522 | 5.551115123125783e-17 | 4.449557262054371e-16 |

Both clean coarse comparisons pass. Both compensated endpoints meet the strict 3e-12 limits against both comparators. Their two increments fail separately. The sign of K at the peak differs between cases. I used the full signed arrays in all residuals.

## Independent local physics challenge

For every stored first-step transition I used its own entry and exit. I never advanced a calculated exit into another stage. P and S use the stored incoming E and density, respectively. B uses the backward divergence of the oriented plaquette differences. For a hop I assembled the cyclic Hermitian line matrix L directly with diagonal 1, forward coefficient −exp(−iA/2)/2 and conjugate reverse coefficient. For D = −itL, I evaluated the action by a dense solve with the diagonal [5/5] Padé approximation

$$
P = 30240 I + 3360 D^2 + 30 D^4 \qquad
Q = 15120 D + 420 D^3 + D^5
$$

$$
(P - Q) u = (P + Q) z_{\mathrm{in}}
$$

Here Q denotes the odd matrix polynomial only. For the physical integrated current I sampled the equation for j on eight equal subintervals, always from the stored input. The nine closed Newton–Cotes weights were (989, 5888, −928, 10496, −4540, 10496, −928, 5888, 989) times τ/28350. The matrix argument has norm at most 0.025. This diagnostic uses no FFT, direct Taylor propagation, current recovery by continuity, eigensystem or Gauss–Legendre nodes. I checked every affected and inert field, including the mutant-specific coefficient or omission. The finite-precision residuals below give empirical consistency checks. They do not constitute a formal forward error bound.

| Absolute residual over retained transitions | C4 | C5 |
|---|---:|---:|
| Direct force versus saved R12 b | 4.44089e-16 | 8.88178e-16 |
| Candidate hopping amplitude | 1.86190e-16 | 2.22045e-16 |
| R12 hopping amplitude | 1.11022e-16 | 1.24127e-16 |
| R12 signed current integral | 4.33681e-19 | 6.50521e-19 |
| Candidate electric increment from the quadrature | 8.82812e-17 | 1.11781e-16 |
| Any mutant local residual under its stated alteration | 1.73472e-16 | 2.23773e-16 |
| Unchanged fields, all traces | 0 | 0 |

Separately I recomputed the signed continuity, circulation, magnetic and Gauss witnesses on saved states. The 1086 reference line visits cover the XYZ and ZYX visits of the positive-time first steps, using the positive spatial link convention. Recovering the candidate current from the electric increments produced maximum discrepancies of 1.76671e-16 and 2.23020e-16 against R12. See the signed witness entries in [comparison.json](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/audit/second/comparison.json).

I tried to defeat this diagnostic. Treating the mutants as clean produced above-1e-12 residuals exactly at their intended changed stages. A uniform ring offset in Q, a wrong force sign, a wrong S phase, a change to an inert direction and a local phase edit were also detected. An equal +1e-5 potential edit to both saved Y exits at stage 4 left all cross-gaps unchanged. Both independent inert-field checks caught it. The 1e-12 screen here is a sensitivity probe on artificial copies and has no role in §7.

## Reader challenges and §7 review

The four mandatory file attacks per case and the numerical mutations were made on isolated in-memory copies before accepting the independent result. The later comparison also recreated all six archived file and 14 structural challenges per case. These two sets overlap. The original arrays and manifests stayed unchanged.

- The 40 numerical edits per case consist of three E edits at n = 1, 3, 6, one R16 edit at n = 3, one return edit, one gauge edit, one two-amplitude norm scaling, and 33 stage edits. The six B edits per case changed only the selected impulse. The other 27 stage edits changed the real part of component 1 only.
- Each journal matches the corresponding numerical JSON. The saved operands reproduce the prescribed signed changes, including every scaled amplitude. All 93 recorded threshold crossings and 163 unchanged-control entries per case checked out. These are multiple checks on the same edits. None masked an existing miss.
- I also neutralized each retained fault in the numerical readout, reversed the reference signs used for signed controls and reflected the BS offset through both kicks. The reflected BS case still met the two gap conditions and endpoint tests. Both signed residuals rejected it.
- Replacing the result of a clean trace by a copy with a wrong gauge start gave INVALID. Moving that gauge edit to n = 1 with a valid start gave FAIL. Removing a snapshot count and combining it with a failed Y witness, a candidate electric-link edit and an unresolved state ratio gave INVALID. **The candidate track, gauge and Gauss limits were missed.** The Y signed witness then failed, a reference count was missing, and the ratio remained unresolved. This synthetic conflict records an open disagreement with attribution left open.

I reduced independent flags for unresolved ratios, candidate misses and invalid evidence using bits 1, 2 and 4. The highest occupied bit selects INVALID, FAIL, INCONCLUSIVE or, with no bits, PASS. Bitwise union gives the pair while preserving each case's reasons. The displayed order puts missed candidate limits before failed witnesses. An independent ordered test then checked valid starts, impossible maxima, all applicable limits and the BS conditional.

For y > δ the accepted interval is inclusive at 3.5 and 4.5. At or below δ = 1e-11, no division occurs. A coarse x > 4.5δ fails and a smaller or equal x is unresolved. The reference table is mandatory context. A decision change warrants a sensitivity flag without changing the candidate verdict.

The initial reducer exercised 616 rule probes including strict boundaries, missing entries, nonfinite values, inactive controls, ratio endpoints and mixed outcomes. A second review used 27 negative variants per case, yielding 22 INVALID, four FAIL and one INCONCLUSIVE per case. Both reductions agreed on all 64 ordered combinations of the eight possible reason sets. The synthetic aggregate counts were 48 INVALID, 12 FAIL, three INCONCLUSIVE and one PASS. These counts are separate from the actual verdicts. The archived jobs separately report 699 synthetic and byte checks and 34/34 rule mutations detected. I verified those receipts without rerunning the trial programs.

### Corrections and qualifications

The [independent summary](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/audit/second/derived.json) agreed exactly on 149 of 152 numeric summary entries. All candidate limits, both energy tables, all state differences, signed mutant gates and all ratio decisions agreed. I retained the original outputs. Comparing under the archive's reduction conventions accounted for the other three entries.

| Quantity | First derivation | Archive and reconciled value | Explanation |
|---|---:|---:|---|
| C4 reference norm maximum | 0 | 2.220446049250313e-16 | At m = 12 both degrees differ when all four squared matter terms are summed together at each site. |
| C5 reference Gauss maximum | 7.91033905045424e-16 | 7.840950111415168e-16 | Same density grouping, both degrees at m = 24. |
| C5 minimum force peak | 3.4713941446940106 | 3.47139414469401 | Independent spatial differences versus the saved signed R12 force. |

I used grouped real and imaginary squares for the first density pass and math.fsum for total N and H. A second calculation used math.fsum for each site's four squares as well. This also resolves three edited Gauss discrepancies of about 3.47e-18 at C4 n = 1, 3 and C5 n = 6. Matching link multiplication order removed a last-bit difference in an auxiliary hopping-energy term. The 360 sets of state functionals, all endpoint energies and 5394 component peak checks in the detailed comparison agree with the archived convention. No measured threshold or retained numerical result was changed.

The initial independent bit reducer treats an invalid gauge start and a breached overall gauge maximum as two flags. That overcounts candidate blame in this artificial case. Its isolated threshold probes also permit inconsistent first-step and maximum inputs. The ordered review in [compare.py](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/audit/second/compare.py) corrects the attribution and explicitly checks impossible maxima. It governs the negative examples above. The original bit result for both retained cases is unchanged. Reflecting only the post-B snapshots was insufficient to invert both BS errors during test development. Reflecting the intervening offset as well exposed both signed errors.

A separate edge affects the archived standalone scalar checker. By static inspection, finite inputs such as x = 1e308, y = 1e-10 overflow the binary64 quotient. The interval expression in [the standalone rule](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/work/m12-primary/trial/protocol/05_VERDICT.py) would classify the infinite quotient as FAIL. The full [measurement path](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/work/m12-primary/trial/measure.py) explicitly raises on a nonfinite quotient and §7 calls for INVALID on numerical breakdown. I used INVALID in this synthetic probe. No actual division here overflowed. This edge limits a general claim about the isolated reducer. It is not a failure of a retained arm.

For the auxiliary eigen report I checked metadata and counts for every file and array, peak locations against saved fields, peak arithmetic against the quoted fresh values and the reported rollups. Its maximum reported relative errors were 5.539934107707773e-12 at C4 E[17,2,4,5,1] and 3.656707347238666e-10 at C5 E[17,0,4,2,1], both in the 24-step candidate files. These use fresh values as denominators. They are separate from the §5 absolute state distances. The fresh histories are unavailable for an independent all-entry reduction. The local equation probes cover stored first-step transitions only. Later states, gauged states and reverse returns were compared as saved. This audit makes no claim to a second independent full evolution.

## Claim register

The review dispositions are **15 CONFIRMED, 0 REFUTED, 3 QUALIFIED**. They describe the scope of the evidence independently of the numerical verdicts. The [machine-readable register](../data/m12_2_claims.json) maps each row to its evidence.

| ID | Subject | Disposition | Finding |
|---|---|---|---|
| A01 | Revision and custody | CONFIRMED | The local source tree, staged inventory, solver, accepted task, two producer seals, handoff and analysis manifest match their recorded digests. |
| A02 | Cardinality | CONFIRMED | Both cases have their scheduled levels, starts, indices, shapes, types and complete archives. No reported job failed or was interrupted. |
| A03 | Eligibility | CONFIRMED | Both decoded starts meet the initial, activity, coverage and gauge-start requirements. Integer Gauss holds before rounding. |
| A04 | Reference health | CONFIRMED | Both reference degrees agree within the bound at every saved time and pass the reference norm and Gauss limits. |
| A05 | State agreement | CONFIRMED | All six first-step and whole-history comparisons meet the strict limits without gauge or phase alignment. |
| A06 | Traces | CONFIRMED | All required entry and exit byte comparisons, B copies, first-step stage gaps and both impulse checks pass. |
| A07 | Gauge and returns | CONFIRMED | All valid gauge starts, gauged histories, single-step returns, Gauss maxima and norm maxima meet their bounds. |
| A08 | Local equations | CONFIRMED | The retained first-step transitions agree numerically with the specified clean or altered equations in the independent local checks. |
| A09 | B | CONFIRMED | Both reversed-impulse controls exceed the required E gap and match the predicted signed error. Gauss alone misses each. |
| A10 | BS | CONFIRMED | Both signed changes and impulse gaps are witnessed. Both compensated endpoints pass against clean and R12. |
| A11 | X, Y, Z | CONFIRMED | Each first-visit sign flip is detected in its own electric component with the predicted sign and a normal second visit. |
| A12 | S2 and P | CONFIRMED | Each omitted phase or drift is visible at the intended stage and exceeds its required final component gap. |
| A13 | Reader sensitivity | CONFIRMED | All scheduled storage and numerical challenges have supporting evidence and were independently detected. |
| A14 | Refinement | CONFIRMED | All candidate and R12 pairs resolve inside the inclusive interval. No decision is implementation-sensitive. |
| A15 | Section 7 | CONFIRMED | The two case decisions and their aggregate are PASS with no missed gates, unresolved ratios or missing required measurements. |
| A16 | Execution history | QUALIFIED | The supplied record supports the disclosed first P, the logged release and one collection and assessment. Offline logs cannot prove the absence of unseen work or authenticate remote history independently. |
| A17 | Auxiliary eigen report | QUALIFIED | Retained operands, reported peak arithmetic, hierarchy and cardinalities check out. Fresh operands and global maxima over unretained fresh arrays were not independently regenerated. |
| A18 | Decision scope | QUALIFIED | The actual comparison and reviewed priority cases are supported. A standalone scalar rule can classify a finite-input overflow as FAIL while the full reader raises an error. Bare summaries cannot certify the underlying evidence. |

## Offline verification

Use CPython 3.12.16 and NumPy 2.3.5. Both scripts cap the numerical libraries at one thread before importing NumPy. Run from the supplied artifact root with the audit files together. Each script accepts a root argument, reads only local files and writes JSON to standard output. The comparison checks the frozen derivation and uses its sibling reader. The commands below compare fresh audit output without changing earlier results.

~~~sh
(cd audit/second && shasum -a 256 -c SHA256SUMS)
python3 -IB audit/second/derive.py . | cmp - audit/second/derived.json
python3 -IB audit/second/compare.py . | cmp - audit/second/comparison.json
~~~

[derive.py](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/audit/second/derive.py) is the independent raw-data calculation. [compare.py](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/audit/second/compare.py) reconciles the archived output, tests the second decision path and audits provenance. The two scripts reproduced byte-identical JSON from a second working directory on this machine. A byte difference on a different numerical stack warrants examination of the reported values. These readers are for this sealed package. An input-integrity failure stops the offline verification and cannot authorize a positive result. They do not reconstruct missing data or replace the registered incident procedure.

The [derivation receipt](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/audit/second/derivation-receipt.json) and [comparison receipt](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/audit/second/comparison-receipt.json) contain the UTC times, commands, local machine class, interpreter, library version, elapsed times, exit codes, stdout digests and stderr counts. The comparison JSON contains driver and job receipts, observed disagreements, per-file array counts, peak locations and checked arithmetic. The [audit checksum list](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/audit/second/SHA256SUMS) covers the report, scripts, results, dispositions and receipts. The audit itself involved no external publication or transmission.
