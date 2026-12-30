# M12.2 · Coupled three-dimensional step

**Scope**: This test covers the prescribed split map on periodic unit lattices of size $4\times5\times6$ and $5\times6\times7$ through $T=0.15$. Binding, a continuum limit, long-time stability, vacuum propagation, the origin of electromagnetism and benchmark scores are outside its scope.

## 1. Equations and observables

Use two complex amplitudes $z_r$, noncompact real links $A_{ra},E_{ra}$, unit spacing and $\hbar=1$, with $q=\kappa=\lambda=1/2$. Let $D_a^+f_r=f_{r+a}-f_r$, $D_a^- f_r=f_r-f_{r-a}$, $U_{ra}=\exp(iqA_{ra})$, $\rho_r=z_r^\dagger z_r$ and $\bar\rho$ the fixed spatial mean of the initial density. Count the three plaquette orientations once per site.

$$
F_{rab}=D_a^+A_{rb}-D_b^+A_{ra}\qquad
b_{ra}(A)=\sum_{b\ne a}D_b^-F_{rab}\qquad
j_{ra}=2\kappa\mathrm{Im}(z_r^\dagger U_{ra}^*z_{r+a})
$$

$$
H=\tfrac12\sum_{ra} E_{ra}^2+\tfrac12\sum_{r,a\lt b}F_{rab}^2+
\kappa\sum_{ra}\lVert z_{r+a}-U_{ra}z_r\rVert_2^2+
\tfrac{\lambda}{2}\sum_r\rho_r^2
$$

$$
N=\sum_r\rho_r\qquad G_r=\sum_a D_a^-E_{ra}-q(\rho_r-\bar\rho)
$$

$$
(L_a z)_r=\kappa(2z_r-U_{ra}^*z_{r+a}-U_{r-a,a}z_{r-a})\qquad
i\dot z=\sum_a L_a z+\lambda \rho z\qquad \dot A=-E\qquad \dot E=b(A)-qj
$$

We applied P B X Y Z S Z Y X B P. Each P shifts $A$ by $-\tau E$ and each B shifts $E$ by $\tau b(A)$, with $\tau=h/2$. An axis transports both components simultaneously by $\exp(-i\tau L_a)$ at fixed $A$ and adds $-qQ_a$ to $E_a$, with $Q_a=\int_0^\tau j_a(t)\mathrm{d}t$. S applies $\exp(-ih\lambda\rho_r)$ at the entry density. The inputs, equations, Maxwell term and map were supplied. No projection, phase alignment or renormalization was applied.

The candidate $C$ uses FFTs after transforming each periodic line to its mean link phase. A density prefix fixes current differences. The conserved sum of line currents fixes the additive constant. The direct calculation forms $c_0=z_{\rm in}$ and $c_{j+1}=(-i\tau)L_ac_j/(j+1)$, then sums through degree 12 or 16. Each current term from $c_j^\dagger U^* c_k$ is integrated with weight $\tau/(j+k+1)$. Both degrees share a method. The signed magnetic scatter is implemented separately.

For each $m=6,12,24$, the step is respectively $1/40,1/80,1/160$. Every history starts from the specified integers. The distance $d$ is the largest absolute scalar difference across both matter components (complex modulus) and all real links. The first, eleven-stage and full-track tests compare $C$ to $R_{12}$ after the first step, after each first-step stage and at all integer times including zero. The B errors compare the two trace increments individually to $K_m=(h_m/2)b(A_{\rm mid})$ from $R_{12}$, after the first P. Return uses one negative step from a copy of the first ordinary candidate endpoint. Gauge compares the transformed history with $(e^{iq\chi}z,A+D^+\chi,E)$ applied to each ordinary state. Norm drift is $\lvert N_n/N_0-1\rvert$. The Gauss readout is $\lVert G\rVert_\infty$.

The refinement inputs are $e_m=\lvert H_m/H_0-1\rvert$ and $d_m=d(v_m,v_{2m})$ for endpoints at the same $T$. For each of $(e_6,e_{12}),(e_{12},e_{24}),(d_6,d_{12})$, divide only if the second number exceeds $10^{-11}$. Require $3.5\le x/y\le4.5$. At the floor, $x\gt4.5\times10^{-11}$ fails and a smaller or equal $x$ is inconclusive. The reference receives the same diagnostic. The [registered plan](https://github.com/openwave-labs/openwave/blob/5e5c23d4d697e767cf010f5477dbec1f5c84fae6/openwave/xperiments/m12_torphy/research/tasks/m12_2_task_details.md) §§5–7 fixes every comparison, gate and veto.

## 2. From equations to code

All source links refer to the [public solver revision](https://github.com/fiedorowiczsz-eng/torus-physics/tree/34e981366ec986c23cc4b737028957258147e8a0/openwave) tagged [openwave-m12-2-registration](https://github.com/fiedorowiczsz-eng/torus-physics/tree/openwave-m12-2-registration). File anchors refer to that revision, including the code used to make the traced copies.

| Quantity | Code and check |
| --- | --- |
| $N,G,H$, density, plaquettes and $b$ | [density, divergence, curl, magnetic_force · m12.py:17–42](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12/m12.py#L17-L42), [gauss, energy · m12.py:67–76](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12/m12.py#L67-L76), [direct sums · measure.py:151–224](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/measure.py#L151-L224) |
| FFT action, current and complete step | [line_data, axis_flow · m12.py:78–104](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12/m12.py#L78-L104), [step · m12.py:106–130](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12/m12.py#L106-L130) |
| Reference scatter, line action and stage sequence | [magnetic_force, axis_flow · taylor.py:71–126](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/taylor.py#L71-L126), [trajectory · taylor.py:134–188](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/taylor.py#L134-L188) |
| Trace provenance, schedules and deliberate faults | [observed, ordinary, mutant · candidate.py:35–114](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/candidate.py#L35-L114), [patches · build_variants.py:12–37](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/build_variants.py#L12-L37), [inspect, inspect_fault · integrity.py:108–175](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/integrity.py#L108-L175) |
| Distance, track, return, gauge and two B increments | [_peak, _distance · measure.py:113–149](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/measure.py#L113-L149), [_ordinary, _increment, _trace · measure.py:235–320](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/measure.py#L235-L320) |
| Activity, refinement and signs | [_reference_activity, _eligibility · measure.py:321–400](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/measure.py#L321-L400), [_refinement, _fault · measure.py:401–520](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/measure.py#L401-L520), [analyze · witnesses.py:41–79](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/witnesses.py#L41-L79) |
| Negative tests, recorded decisions | [_edits, _challenge · measure.py:571–763](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/measure.py#L571-L763), [grade · grade.py:70–122](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/grade.py#L70-L122), [rate, case, assess · 05_VERDICT.py:41–130](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/protocol/05_VERDICT.py#L41-L130) |
| Additional array reconstruction | [transport · audit_eigen.py:195–224](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/audit_eigen.py#L195-L224), [step, reconstruct · audit_eigen.py:233–329](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/audit_eigen.py#L233-L329), [summarize, run · audit_eigen.py:956–1022](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/audit_eigen.py#L956-L1022) |
| Source, storage, collection and comparison | [sources, stage · prepare.py:38–99](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/prepare.py#L38-L99), [collect, authorize · run.py:112–178](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/run.py#L112-L178), [assess · run.py:200–216](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/run.py#L200-L216) |

## 3. Registration, disclosure and collection

The [registration](https://github.com/openwave-labs/openwave/pull/861) fixed the inputs, observables and thresholds. The [merge](https://github.com/openwave-labs/openwave/commit/5e5c23d4d697e767cf010f5477dbec1f5c84fae6) registered the plan on 30 December 2026 at 17:10:31 UTC. The maintainer commit added the archive, the vacuum definition and roadmap entries. The task page remained byte-identical to the reviewed page. [Approval and undertakings](https://github.com/openwave-labs/openwave/pull/861#pullrequestreview-6563727428) are part of this record.

On 30 December 2026, before the registration merge, the maintainers [reported in §2](https://github.com/openwave-labs/openwave/pull/861#pullrequestreview-6562944753) an observation on C4 and C5. From the public input bytes their script applied the first coarse P, `A − E/80`. It inspected the resulting intermediate state, computed the plaquettes, magnetic force, proposed B impulse and half that impulse (the ideal BS gap), and reported the change in A and the initial energy and norm. They reported both magnetic-activity floors cleared by three orders of magnitude. Two independent agents repeated that check. No B update, hopping or on-site stage followed on either case. They ran no candidate, reference or comparison on C4 or C5.

[The author's pre-merge decision](https://github.com/openwave-labs/openwave/pull/861#issuecomment-8227417881) treats this specific observation as input qualification for the retirement rule. Both cases, input bytes, schedules and thresholds stand unchanged. **The first P was observed.** The disclosure applies to this specific prior inspection only. No later stage or outcome may be inferred from it. Separate any subsequent access in a dated log.

The log records one collection and one assessment. The collection began at 17:15:43 UTC on the author's machine. Both producers completed before comparison. The [separate handoff record](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/logs/independent-anchor.json) at 17:15:52 UTC fixes `1f9bdaf18406224748071138f94a84106d29ced4ed63f31711ad8fc2b7fe7bf3`. The single assessment started at 17:16:02 UTC. All times are from the [access log](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/logs/access.jsonl). Numerical library thread limits were set to one. The run used binary64 and complex128 with CPython 3.12.16 and NumPy 2.3.5 on a little-endian x86-64 laptop using Accelerate. The development cases and preliminary pilots are excluded. I retained both initial inputs and the registered limits. The local record does not independently attest to its own completeness or measure library thread usage.

## 4. Registered results

**C4 PASS · C5 PASS · aggregate PASS.** The first table gives maxima over three resolutions. The transport and magnetic minima use the first coarse R12 step. Verdicts use unrounded values.

| Readout | C4 | C5 | Strict bound |
| --- | ---: | ---: | ---: |
| First step | 3.142915e-16 | 4.449557e-16 | < 3e-12 |
| All 11 first-step stages | 3.142915e-16 | 4.51828e-16 | < 3e-12 |
| B1 increment error vs K | 1.387779e-17 | 1.734723e-17 | < 3e-12 |
| B2 increment error vs K | 2.081668e-17 | 1.387779e-17 | < 3e-12 |
| Full trajectory | 3.420248e-15 | 4.345343e-15 | < 3e-11 |
| Return | 7.076311e-16 | 8.252326e-16 | < 3e-12 |
| Gauge | 2.664535e-15 | 2.664535e-15 | < 2e-11 |
| Gauss | 4.538037e-15 | 5.294376e-15 | < 2e-11 |
| Relative norm drift | 6.217249e-15 | 1.321165e-14 | < 1e-11 |

The largest state differences were both at step 24 of 24. C4 peaked at site (3,4,5) in component 0 and C5 at (4,1,6) in component 1. Indices start at zero.

### Eligibility

| Readout | C4 | C5 | Strict bound |
| --- | ---: | ---: | ---: |
| Initial energy | 93.86119 | 158.1596 | > 0 |
| Initial norm | 10.53613 | 17.76172 | > 0 |
| Initial Gauss | 1.387779e-17 | 2.081668e-17 | < 2e-13 |
| Weaker component peak | 0.3204078 | 0.3425048 | > 1e-2 |
| Minimum gauge-gradient peak | 1.8125 | 1.875 | > 1e-3 |
| Minimum plaquette peak | 1.372629 | 1.408773 | > 1e-3 |
| Minimum magnetic force peak | 3.557371 | 3.471394 | > 1e-3 |
| Minimum P shift | 0.001436513 | 0.001516142 | > 1e-6 |
| Minimum axis kick | 0.0006030702 | 0.0007916105 | > 1e-6 |
| Minimum matter change | 0.0007040088 | 0.0007996675 | > 1e-6 |
| R12 vs R16 | 0 | 0 | < 3e-13 |
| Reference Gauss | 8.604228e-16 | 7.84095e-16 | < 2e-11 |
| Reference norm drift | 2.220446e-16 | 2.220446e-16 | < 1e-11 |
| Initial gauge | 5.551115e-17 | 5.551115e-17 | < 2e-11 |

R12 and R16 agreed to the recorded precision at the saved times. This is a check on the series truncation within this arithmetic.

### Step refinement

All six candidate ratios and all six contextual reference ratios fell in the inclusive interval [3.5, 4.5]. Every denominator exceeded the floor. No decision changed with the implementation.

| Case and arm | $e_6$ | $e_{12}$ | $e_{24}$ | $d_6$ | $d_{12}$ | $e_6/e_{12}$ | $e_{12}/e_{24}$ | $d_6/d_{12}$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C4 C | 0.0001253522 | 3.129699e-05 | 7.821685e-06 | 0.0004278683 | 0.00010686 | 4.0052467 | 4.0013102 | 4.0040078 |
| C4 R12 | 0.0001253522 | 3.129699e-05 | 7.821685e-06 | 0.0004278683 | 0.00010686 | 4.0052467 | 4.0013102 | 4.0040078 |
| C5 C | 0.00011772 | 2.939266e-05 | 7.345836e-06 | 0.0004086009 | 0.0001020387 | 4.0050797 | 4.0012685 | 4.0043711 |
| C5 R12 | 0.00011772 | 2.939266e-05 | 7.345836e-06 | 0.0004086009 | 0.0001020387 | 4.0050797 | 4.0012685 | 4.0043711 |

| Case | Steps | Endpoint $d(C_m,R_{12,m})$ | $e_m(C)-e_m(R_{12})$ |
| --- | ---: | ---: | ---: |
| C4 | 6 | 1.127095e-15 | -6.661338e-16 |
| C4 | 12 | 1.410082e-15 | -8.881784e-16 |
| C4 | 24 | 3.420248e-15 | -2.220446e-15 |
| C5 | 6 | 1.626486e-15 | -1.332268e-15 |
| C5 | 12 | 2.461499e-15 | -2.220446e-15 |
| C5 | 24 | 4.345343e-15 | -4.440892e-15 |

## 5. What the deliberate faults show

All seven deliberate faults per grid were exposed on the first coarse step. The table gives peak absolute differences against R12 or the indicated comparator. For BS, the first two differences compare the two separate increments with the common reference K.

| Readout | C4 | C5 | Required |
| --- | ---: | ---: | ---: |
| Both signs reversed, E | 0.2312781 | 0.2106163 | > 1e-6 |
| BS first increment error vs K | 0.02890976 | 0.02632704 | > 1e-7 |
| BS second increment error vs K | 0.02890976 | 0.02632704 | > 1e-7 |
| BS endpoint vs clean | 2.775558e-17 | 5.551115e-17 | < 3e-12 |
| BS endpoint vs R12 | 3.142915e-16 | 4.449557e-16 | < 3e-12 |
| X flip, endpoint E component gap vs R12 | 0.00120614 | 0.001594645 | > 1e-7 |
| Y flip, endpoint E component gap vs R12 | 0.001617249 | 0.001585885 | > 1e-7 |
| Z flip, endpoint E component gap vs R12 | 0.001726953 | 0.001823239 | > 1e-7 |
| S skipped on second amplitude | 0.0007184076 | 0.0008369355 | > 1e-8 |
| Trailing P omitted | 0.00263979 | 0.002666668 | > 1e-7 |
| Largest signed residual | 1.606517e-16 | 1.811702e-16 | < 3e-11 |

The BS variant moves half of the first magnetic impulse to the second. Its two signed differences from the clean increments should be $-K_6/2$ and $+K_6/2$. Both errors cancel at the endpoint in exact arithmetic. Both BS endpoints passed the ordinary first-step bound even against R12, while both individual impulse tests rejected the mutant.

Reversing both magnetic signs changes the endpoint electric field relative to clean by $-2h b(A_{\rm mid})$. Its coarse Gauss residuals were $2.50\times10^{-16}$ and $3.47\times10^{-16}$. A Gauss-only check would miss this change. Each axis flip changes the corresponding component relative to clean by $+2qQ_a$ from the first visit. Signed residuals measure the departure from these predictions.

For the supplemental signed check we used $A_{\rm mid}\cdot\Delta E_i/(\tau\sum F_{\rm mid}^2)$ with the dot product over positive links. Discrete summation by parts gives one for each clean magnetic impulse. At the coarse step, the two ratios rounded to $(1,1)$ for clean, $(-1,-1)$ for B and $(0.5,1.5)$ for BS on both grids. The individual, unrounded [C4](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/work/m12-primary/analysis/C4_witnesses.json) and [C5](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/work/m12-primary/analysis/C5_witnesses.json) records retain the signed values. This diagnostic adds no verdict threshold.

## 6. Cross-checks and evidence

The reader detected all 80 numeric edits, including 66 individual stage edits, and 40 storage or structural challenges. The 699 scalar and static checks and 34 rule mutations are a separate layer. The archive has 45 saved states per case for each of $C,C^\chi,R_{12},R_{16}$ including starts. The ordinary candidate first-step traces and the seven fault traces per case matched their unobserved counterparts byte for byte at exit.

A third calculation used Hermitian diagonalization and eight-node Gaussian quadrature. It accounted for 32/32 NPZ files, 474 arrays and 982,308 entries (981,950 numeric and 358 text). No array comparison is missing. The largest absolute differences were $3.428825\times10^{-15}$ and $4.345343\times10^{-15}$. The largest elementwise relative difference was $3.65671\times10^{-10}$ in C5 at $m=24$, $n=17$, $E_y(0,4,2)$. The reconstructed value there was about $-1.426\times10^{-6}$ and the absolute difference about $5.21\times10^{-16}$. Relative differences divide by the modulus of the reconstructed element. They have no registered threshold. The [validation receipt](../data/m12_2_receipt.json) and [file-level table](../data/m12_2_files.csv) give exact locations and counts. All methods share a machine and library.

### Author-side independent review under §7

On 30 December 2026 a separate AI auditor tried to refute the two decisions on the saved inputs and states. It froze its [first reductions](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/audit/second/derived.json) before comparing them with the assessment. The [full report](m12_2_second_audit.md), [claim register](../data/m12_2_claims.json) and [comparison](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/audit/second/comparison.json) give **15 CONFIRMED, 0 REFUTED and 3 QUALIFIED**. These are review dispositions. The registered numerical decisions remain PASS for each case and for the pair. There were no missed candidate limits, failed witnesses, missing required measurements or unresolved ratios.

The review reconstructed the integer constraints on 330 sites, compared 360 forward states and checked 286 retained first-step transitions locally. It used a diagonal Padé [5/5] approximation for each stored hopping input and a nine-point closed Newton–Cotes rule for the current. No computed state was fed to the next transition. The largest local residual across the reported checks was $8.88\times10^{-16}$ in the force. The auditor also reproduced fault and reader failure paths. Of 152 numerical summary entries, 149 matched directly. Grouping the density sum as in the measurement code and matching the force reduction accounted for the other three. Original numbers, thresholds and cases were retained.

These checks used the same machine and numerical libraries. The three qualifications concern the limits of local provenance, the absence of the full fresh diagonalization histories for a second global reduction, and a synthetic overflow in the isolated ratio rule. For example $10^{308}/10^{-10}$ overflows binary64. The [standalone test](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/protocol/05_VERDICT.py#L41-L54) would report FAIL while the [full measurement](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/measure.py#L401-L416) raises a numerical error, requiring INVALID under §7. Every registered ratio here was finite. The separate offline reader now rejects nonfinite quotients as INVALID. The pinned implementation and its records remain unchanged. The signed failure probes and corrected priority tests are documented in the review. If a candidate limit is missed alongside a failed witness, the missed limit is reported first and remains an open candidate–reference disagreement.

A separate [document review](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/audit/note/REVIEW.md) checked all displayed results, thresholds and source anchors. I corrected the impulse and current labels, narrowed the custody and execution claims, and added direct links to the unrounded endpoint data after that review. The [earlier draft](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/notes/snapshot/reviewed_note.txt) and [final mechanical recheck](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/checks/note_current.json) preserve that distinction. AI assisted with execution, analysis, review and drafting. The author-side checks are separate from maintainer review.

## 7. Minimal inspection set

1. [Field operations and solver](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12/m12.py#L17-L130).
2. [Task page](../tasks/m12_2_task_details.md) and [registered criteria](https://github.com/openwave-labs/openwave/blob/5e5c23d4d697e767cf010f5477dbec1f5c84fae6/openwave/xperiments/m12_torphy/research/tasks/m12_2_task_details.md) together with the [dated observation](m12_2_disclosure.md).
3. [Validation receipt](../data/m12_2_receipt.json) with [retained case evidence](https://github.com/fiedorowiczsz-eng/torus-physics/tree/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/work/m12-primary/analysis).
4. [Offline reader](../scripts/m12_2_reproduce.py) with the [sealed record](https://github.com/fiedorowiczsz-eng/torus-physics/tree/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results) at `82168197286da0a1f4623cf31c9b045d98e5d1d8`.

### Reproduce the headline numbers

From the OpenWave repository root, with CPython 3.12.16 and NumPy 2.3.5, fetch only the results directory into a fresh sibling checkout. The detached revision fixes the bytes even if a ref moves. All calculations below read stored data. The [access log](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/logs/access.jsonl) and [note history](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/notes/CHANGES.md) distinguish the original execution from later checks.

~~~sh
set -eu
git clone --filter=blob:none --no-checkout --depth 1 --branch openwave-m12-2-results \
    https://github.com/fiedorowiczsz-eng/torus-physics.git ../m12-evidence
git -C ../m12-evidence sparse-checkout set --no-cone /openwave/m12_2/results/
git -C ../m12-evidence checkout --detach 82168197286da0a1f4623cf31c9b045d98e5d1d8
record=../m12-evidence/openwave/m12_2/results
(cd "$record" && printf '%s  SHA256SUMS\n' 8ea84a205c63c0b3b2fda8ff3daa9a6e9c96aaf2f721080fef51e9bdbf2bc816 | shasum -a 256 -c - && shasum -a 256 -c SHA256SUMS)
python3 -IB openwave/xperiments/m12_torphy/research/scripts/m12_2_reproduce.py "$record/work/m12-primary"
~~~

The expected [JSON output](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/checks/headlines.json) contains `largest_track` per case, six level records, the deliberate B and BS errors, the case verdicts and `phase` for the pair. CSV paths start at `work/m12-primary/record/raw/` in the archive. The receipt records the original commands for provenance. To repeat all seven offline checks on the recorded stack, run `(cd "$record" && python3 -IB verify.py)` after inspecting the [verification code](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/verify.py). The original trial stays sealed.

The short reader recomputes the track, stage, return and impulse discrepancies and applies the decision rules to the authenticated complete summaries. It consumes the archived eligibility, gauge, norm, refinement and witness records. Running it never repeats an evolution. The [custody checker](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/check_record.py) verifies the staged trial inventory, access-log chain, seals and selected receipt fields. The [summary](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/checks/record.json) retains selected unrounded peaks. Full level and endpoint values are in the [C4](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/work/m12-primary/analysis/C4_diagnostics.json) and [C5](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/work/m12-primary/analysis/C5_diagnostics.json) diagnostics under `levels` and `refinement.endpoints`. The [document checker](https://github.com/fiedorowiczsz-eng/torus-physics/blob/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results/audit/note/verify.py) separately compares source copies, receipt commands and times, counts and the CSV with retained records. The full verification covers both checkers. A successful short read covers only the named metrics and the decision inputs it authenticates.

The comparison addresses the supplied split step. Agreement between implementations leaves splitting error with respect to continuous time. Three step sizes provide a finite refinement check. No aspect of the test establishes a new order theorem, an electromagnetic vacuum mechanism or a change to `MODELS.md`. The author supplied the results and the separate assessment for maintainer review.
