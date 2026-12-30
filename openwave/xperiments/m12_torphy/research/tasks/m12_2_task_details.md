# M12.2 — Does the coupled three-dimensional step match its equations?

> [M12 roadmap](../m12_roadmap.md#backlog) · Author-run · Proposed registration, 2026-12-30 · [Discussion #790](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20889447)

**Scope** — This test covers the canonical eleven-stage map on two periodic grids of unit spacing through $T=0.15$ at the specified time steps and tolerances. No outcome changes a `MODELS.md` cell.

## 1. Task planning

[M12.1](../findings/m12_1_method_note.md) checked a longitudinal frequency. Its second matter component, transverse transport and plaquette forces were inactive. This task asks whether the FFT solver advances both amplitudes, integrates the oriented current on each axis and applies both magnetic impulses with the specified signs and magnitudes.

**Why inspect the stages?** The two B updates use the same magnetic force. Moving half of the first impulse to the second leaves the full-step state unchanged in exact arithmetic. An endpoint check can therefore miss a wrong implementation. Section 6 requires the reader to detect this fault in both increments. It also checks a sign reversal that can preserve Gauss's law.

**Supplied and measured.** The lattice, coupling, Maxwell term, initial data and split map are supplied. The implementations advance the fields using integrated currents. The reference also records the signed currents for the first step at each resolution. The reader measures discrepancies, constraints, reversibility, gauge covariance and refinement. This task cannot establish particle binding, a continuum limit, vacuum propagation or the origin of electromagnetism.

### Order of work

1. **Development completed.** Earlier checks on $4^3$, $5^3$ and $3\times4\times5$ informed the design. The D4 and D5 rehearsal exercised the measurement procedure on separate inputs, including all seven faults per case. The [development record](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/design.json#L1) contains summaries and file hashes. All such observations are retrospective and excluded from the primary verdict. The vacuum and electrostatic pilots are outside this task.
2. **Registration proposed.** This document and the backlog entry define the inputs, tests, decisions and exact source revision. C4 and C5 have known inputs and unobserved trajectories. Their static bytes can be checked without an evolution. There is no blinding. The author supplies the compute.
3. **Primary comparison reserved.** Require the public code at the exact revision in section 8, the merged OpenWave registration and the author's release to run. Retain the accepted plan and its full commit ID. Run each prescribed arm once per case, including the specified observation copies. No seed selection, substitute case, discarded step or favourable rerun. Keep every attempt. Disclose any early access to a primary trajectory and retire that case from prospective use. Any replacement experiment needs a new, dated plan.
4. **Definition of done.** Report the two case decisions and the aggregate under section 7, with every failure or missing measurement, a review by a second auditor and the reproducible evidence in section 8. Close the task through a separate results submission even for a negative or inconclusive outcome. Until then the task remains open.

## 2. System of record

Use the [canonical system and step](../m12_theory_canonical.md) on a periodic unit lattice. Each site $r$ carries $z_r\in\mathbb C^2$. The positive links carry noncompact real $A_{ra},E_{ra}$, with axes $a=0,1,2$ in $X,Y,Z$ order. Set $\hbar=1$ and $\kappa=\lambda=q=1/2$. Let $V$ count sites, $D_a^+f_r=f_{r+a}-f_r$, $D_a^- f_r=f_r-f_{r-a}$, $U_{ra}=\exp(iqA_{ra})$, $\rho_r=z_r^\dagger z_r$ and $\bar\rho=V^{-1}\sum_r\rho_r(0)$. Hold this last value fixed.

```math
\begin{aligned}
F_{rab}&=D_a^+A_{rb}-D_b^+A_{ra},&
b_{ra}(A)&=\sum_{b\ne a}D_b^-F_{rab},\\
j_{ra}&=2\kappa\,\mathrm{Im}(z_r^\dagger U_{ra}^*z_{r+a}),&
G_r&=\sum_a D_a^- E_{ra}-q(\rho_r-\bar\rho),\\
(L_a z)_r&=\kappa(2z_r-U_{ra}^*z_{r+a}-U_{r-a,a}z_{r-a}),&
i\dot z_r&=\sum_a(L_a z)_r+\lambda\rho_r z_r,\\
\dot A_{ra}&=-E_{ra},&
\dot E_{ra}&=b_{ra}(A)-qj_{ra}.
\end{aligned}
```

Count each plaquette once. Use these expressions for total matter norm and energy.

```math
\begin{aligned}
N &= \sum_r \rho_r,\\
H &= \frac12\sum_{r,a} E_{ra}^2
  + \frac12\sum_{r,a<b}F_{rab}^2
  + \kappa\sum_{r,a}\lVert z_{r+a}-U_{ra}z_r\rVert_2^2
  + \frac{\lambda}{2}\sum_r\rho_r^2 .
\end{aligned}
```

The map $S_h$ applies **P B X Y Z S Z Y X B P** in that order. The middle S lasts $h$. Every other stage lasts $\tau=h/2$. Use signed time for reverse steps.

| Stage | Exact update within the splitting |
| --- | --- |
| P | $A\gets A-\tau E$ |
| B | $E\gets E+\tau b(A)$ |
| X, Y, Z | With $A$ fixed, evolve all bonds of the entire axis together by $z\gets\exp(-i\tau L_a)z$. Add $-qQ_a$ to $E_a$, with $Q_{ra}=\int_0^\tau j_{ra}(t)\mathrm{d}t$ over that same axis flow. Other electric components are unchanged. |
| S | Multiply both components at each site by $\exp(-ih\lambda\rho_r)$ using the density **at entry to S**. |

No Gauss projection, line-closure adjustment, gauge fixing of outputs, phase alignment, norm reset, artificial damping or per-step recomputation of the background. Loop phases contribute to the current. A per-bond sweep would change the map.

## 3. Inputs and SHA-256 digests

| Case | Grid | Sites | Use |
| --- | --- | ---: | --- |
| D4 | $4\times5\times6$ | 120 | Method rehearsal only |
| D5 | $5\times6\times7$ | 210 | Method rehearsal only |
| C4 | $4\times5\times6$ | 120 | Reserved primary case |
| C5 | $5\times6\times7$ | 210 | Reserved primary case |

[03_INPUTS.csv](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/protocol/03_INPUTS.csv#L1) uses **integer data** with one text label per row. Its 660 records are ordered by the table above, then zero-based $x,y,z$ with $z$ fastest. The header names the coordinates, four matter integers, three link integers, three electric numerators and the gauge integer. Read the stored bytes. Keep the four cases separate. [04_INPUTS.py](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/protocol/04_INPUTS.py#L1) reconstructs the bytes in memory and rejects a missing or altered file. It cannot update the pins.

For a case `tag` and column `f`, form the ASCII string `M12-3D-v1/tag/x/y/z/f` by substituting the exact case label, decimal coordinates without padding, and the lowercase header name. No trailing newline. With $d$ the unsigned first byte of SHA-256, use $w=2(d\bmod32)-31$. For `u0,v0,u1,v1,ax,ay,az,chi` store $w$ directly. These labels specify one deterministic field per case with no fitted parameters.

$$
z_{r,c}=(u_c+i v_c)/128 \qquad A_{ra}=a_a/64 \qquad \chi_r=w_{\mathrm{chi}}/32
$$

Let $s_r=\sum_{c=0}^1 (u_c^2+v_c^2)$, $M_0=V s$ and $M_{a+1}$ be the line average of $M_a$ along axis $a$, broadcast back along that axis. These are integers because the averaged dimensions divide $V$. Write $r[a:t]$ for the site with coordinate $a$ replaced by $t$. For each of `ex,ey,ez` use that column's word $w_a$ at $r[a:0]$. Store and decode

```math
\begin{aligned}
e_{ra} &= 128V w_a(r[a:0])+
\sum_{t=0}^{r_a}(M_a-M_{a+1})(r[a:t]),\\
E_{ra} &= e_{ra}/(32768 V),\qquad
\bar\rho=\frac{\sum_r s_r}{16384 V}.
\end{aligned}
```

The constant along each line has zero backward difference. Each prefix closes to zero at the last site, so its periodic backward difference is its summand, including at the first site. Summing over axes telescopes to $M_0-M_3=Vs-\sum_r s_r$. Thus the integer recipe enforces the initial Gauss constraint before rounding. It does not impose this identity on the evolved states.

Use round-to-nearest binary64 for each decoded real, including real and imaginary parts separately. Hash each case as the original header plus its original rows, with LF after every line. The whole-file hash includes the header once.

```text
all  59e4ec701a86481d24af8509331f95d657199ec50505e19b6930a38955965ae9
D4   42bfb0dfc7c2639faaeca67393e47abe28336d05daa9dcd9d3ab3dc096807c12
D5   830d64fd5d4227bbf427182887c22ee7d22064bdc6ac901b65ae6aea56035378
C4   205640e07ba63f5b1bd620ea95e92f6ef896e8dffef85aeefaadee27f972c49a
C5   51153b2ffc977a7685977a6cece2dd1fa63e9277827d4a9547482c53b38b9296
```

## 4. Two calculations with separate code

**Candidate.** Use the unmodified normal path of `Model.step` with `omit_first_x=False`. The proposed [solver](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12/m12.py#L106-L130) has SHA-256 `03e3c3e3960c145cf9680c9c591ec9220e4a1c80fbdaca44fb6fb20b048bd75b`. It uses FFT transport and a current reconstructed from continuity and the circulating part. Section 8 identifies the commit and the separate source inventories.

**Reference.** The [direct series calculation](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/taylor.py#L71-L126) starts from the equations and inputs. Use direct periodic indexing and a four-edge scatter of each oriented plaquette with signs $+,+,-,-$ in the order $A_{ra},A_{r+a,b},A_{r+b,a},A_{rb}$. For each axis stage put $u=t/\tau$. On the whole line, independently for each component, form Taylor coefficients and integrate the resulting polynomial current analytically.

```math
\begin{aligned}
c_0&=z_{\rm in},\qquad c_{j+1}=\frac{-i\tau}{j+1}L_a c_j,\qquad z_{\rm out}=\sum_{j=0}^p c_j,\\
Q_{ra}&=2\kappa\tau\,\mathrm{Im}
\sum_{j,k=0}^{p}
\frac{c_j(r)^\dagger U_{ra}^*c_k(r+a)}{j+k+1}.
\end{aligned}
```

The denominator integrates $u^{j+k}$ from zero to one. The signed factor $\tau$ is essential. The two shifted link operators are unitary inverses, so $\lVert L_a\rVert_2\le4\kappa=2$. At the coarsest step $\lVert \tau L_a\rVert_2\le0.025$. At degree 12 the exponential tail in operator norm is bounded by $e^{0.025}(0.025)^{13}/13!\lt 2.5\times10^{-31}$. This bound concerns one exponential in exact arithmetic. It gives no bound on roundoff, the integrated current or the final trajectory.

Compute degree 12 as reference and degree 16 as a truncation check from the same exact input bytes. These two degrees share a method. The comparison uses **FFT versus direct series**. No solver imports, FFT, prefix reconstruction of the evolving current or shared numerical kernels in the reference. Each implementation reads the same input independently, archives its outputs before cross-comparison and records its code SHA. A third, separate reader evaluates the diagnostics from the saved fields by direct sums, using `math.fsum` for real reductions of energy and norm. It checks the input, schedule and hashes before reading values. It cannot regenerate missing evidence.

Use CPython 3.12.16 and NumPy 2.3.5, one numerical library thread, CPU binary64 and complex128. Record versions, numerical library and platform class. No reduced precision, JIT fast math, hardware-specific retuning or GPU path. If these conditions cannot be met, stop and document the proposed amendment before execution.

## 5. Runs and readouts

In the formulas below $C$ denotes the FFT candidate on either pair. C4 and C5 are input labels. Each case starts afresh for $m=6,12,24$ steps of $h_m=0.15/m$ (mathematical values $1/40,1/80,1/160$). Use binary64 `1.0/40`, `1.0/80` and `1.0/160` directly. Stop by integer count. At each level store initial and all full-step states for the candidate $C$, the two reference series $R_{12},R_{16}$ and the gauge-transformed candidate $C^\chi$. The trajectory indexed by $n$ always starts from its own initial data. Do not restart a reference from a candidate checkpoint.

$$
\mathcal G_\chi(z,A,E)=(e^{iq\chi}z,A+D^+\chi,E) \qquad
d(v,w)=\max\left(\lVert z_v-z_w\rVert_\infty,\lVert A_v-A_w\rVert_\infty,\lVert E_v-E_w\rVert_\infty\right)
$$

Here $\lVert\cdot\rVert_\infty$ takes the largest absolute scalar entry, with complex modulus for matter. Compare real potentials without modular reduction. Use the same $\chi$ at every step. Reverse one step from a copy of the first **ordinary candidate** state at each level, using $-h_m$. Save all three returns. There are 45 full-state snapshots per forward trajectory family per case, counting the three starts. For the first ordinary step at **each** level retain all 11 substage states of $R_{12}$, the signed $b(A_{\rm mid})$ and the six signed integrated currents, plus the candidate trace below. Here $A_{\rm mid}$ is the potential after the first P. It stays fixed until the final P.

**Trace without changing the map.** In addition to the unmodified candidate, take one trace of that first step from the same start using a separate copy of the source. The only allowed edits are deep-copy snapshots of $z,A,E$ at entry and after each of the 11 updates, with the stage and axis recorded. No recomputation inside the map. For each B, copy $E$ immediately before and immediately after lines 118 and 128 respectively. No views or references to mutable arrays. Retain the diff. The traced and ordinary final arrays must be identical byte for byte in the same dtype, shape and canonical C order on each level. A difference invalidates the trace and the case. Subject every mutant trace to the same check against its own unobserved version.

Let $\Delta_i$ be the recorded change in $E$ across B number $i$ and $K_m=(h_m/2)b(A_{\rm mid})$ from $R_{12}$. Between the B stages no update reads $E$ to advance $z$ or $A$. Two wrong impulses can therefore add to the right final value. Test their changes individually. Also compare the entire state after **each** of the 11 stages.

### 5.1 Eligibility, evaluated separately on every case

These gates check that the question is well posed. A miss invalidates the case. Keep the observations. No search for replacement inputs is allowed.

| Readout | Rule |
| --- | --- |
| Input integrity | All scheduled files, hashes, case labels, dimensions, indices, precision and nonempty counts match. The ordinary starts of $C,R_{12},R_{16}$ match the decoded arrays exactly. At each level record $g_0=d(C_0^\chi,\mathcal G_\chi C_0)$ separately. Require $g_0\lt2\times10^{-11}$ for eligibility. A wrong starting transformation invalidates the case. A missed gauge limit at a later step with a valid start is a candidate failure. Require complete traces and byte agreement as above. Both $H_0$ and $N_0$ are positive. Initial $\lVert G\rVert_\infty\lt2\times10^{-13}$. |
| Coverage | At the raw start each component's peak exceeds $10^{-2}$. Each axis has $\lVert D_a^+\chi\rVert_\infty\gt10^{-3}$. |
| Magnetic activity | In the first coarse $R_{12}$ step, after the first P, every independent plaquette orientation and every axis of $b$ has peak above $10^{-3}$. |
| Transport activity | In that step each P changes each $A_a$ by a peak above $10^{-6}$. Each of the six axis stages changes its $E_a$ by a peak above $10^{-6}$. Both amplitudes change by a peak above $10^{-6}$ in **each** of the six axis stages and S. Use the difference between exit and entry of the named stage. |
| Reference health | Over all levels and stored times, $d(R_{12},R_{16})\lt3\times10^{-13}$. Both reference trajectories must meet the same Gauss and norm bounds as the candidate below. |

### 5.2 Candidate gates

All inequalities in this table are strict. A single missed limit on one level is a case failure. All maxima include every site, direction and relevant component. No mean can hide a local failure.

| Readout at each level | Limit |
| --- | --- |
| First step $d(C_1,R_{12,1})$ | $3\times10^{-12}$ |
| Maximum $d$ between traced candidate and $R_{12}$ after matching first-step stages 1 through 11 | $3\times10^{-12}$ |
| Each B change separately, $\lVert\Delta_i-K_m\rVert_\infty$ for $i=1,2$ | $3\times10^{-12}$ |
| Entire trajectory $\max_{0\le n\le m} d(C_n,R_{12,n})$ | $3\times10^{-11}$ |
| Return $d(S_{-h_m}(C_1),C_0)$ | $3\times10^{-12}$ |
| Gauge $\max_n d(C_n^\chi,\mathcal G_\chi C_n)$ | $2\times10^{-11}$ |
| Gauss $\max_n \lVert G(C_n)\rVert_\infty$ | $2\times10^{-11}$ |
| Matter norm $\max_n \lvert N(C_n)/N(C_0)-1\rvert$ | $10^{-11}$ |

The normal path must return finite arrays of the declared shapes. Evaluate every diagnostic at full precision. The first-step, return, gauge, Gauss and norm limits carry over from earlier implementation checks. The trajectory limit allows accumulation over 24 steps. The stage checks, additional reference limits, activity margins, mutation thresholds, refinement floor and state refinement were set before the design rehearsal. These tolerances measure implementation agreement. They carry no probability interpretation.

### 5.3 Refinement at the same final time

Write $v_m$ for the candidate endpoint after $m$ steps. Compare the three absolute relative energy errors and the two state differences.

$$
e_m=\lvert H(v_m)/H(C_0)-1\rvert \qquad d_6=d(v_6,v_{12}) \qquad d_{12}=d(v_{12},v_{24})
$$

Apply the same rule to the ordered pairs $(e_6,e_{12})$, $(e_{12},e_{24})$ and $(d_6,d_{12})$. Each compares a coarse quantity $x$ with a finer quantity $y$. For a leading second-order error the expected factor is four. The floor $\delta=10^{-11}$ is a conservative reporting cutoff. Use binary64 comparisons on unrounded measurements.

| Condition | Pair decision |
| --- | --- |
| $y\gt\delta$ | Pass exactly when $3.5\le x/y\le4.5$. Otherwise fail. |
| $y\le\delta$ and $x\gt4.5\delta$ | Fail. Even the cutoff cannot explain the coarse discrepancy at the allowed rate. |
| $y\le\delta$ and $x\le4.5\delta$ | Inconclusive. Do not divide. |

An apparent zero on all three levels does not establish a rate. A failed energy ratio can reflect cancellation at this endpoint. Report it as a failure of this finite-step criterion. The protocol cannot infer an asymptotic order theorem from three time steps.

Repeat the three pair decisions for the endpoints of $R_{12}$ using the same definitions, its own start and the same cutoff. Show both sets of quantities, each endpoint discrepancy $d(C_m,R_{12,m})$ and the difference of the two relative energy errors at each level. Flag any change of pair decision as **sensitive to the implementation**. Keep the candidate's verdict and withhold any broader rate claim. The reference comparison is mandatory context, never a substitute for the candidate's ratios.

## 6. Controls that must fail on the actual inputs

Apply each of the following seven single faults to a separate copy of the **candidate** first coarse step on each case. All run from the exact ordinary start with $h=1/40$. Do not alter the reference or thresholds. Save the minimal source diffs, full mutant outputs and injection trace. The implementation must show the intended alteration was reached exactly where specified. A crash, an unchanged branch or a failure of the wrong diagnostic is insufficient.

| Mutant | Change | Required response against intact $R_{12,1}$ |
| --- | --- | --- |
| B | Change both additions of the magnetic impulse to subtractions. | Peak difference in $E$ above $10^{-6}$. The signed change relative to clean $C_1$ is $-2h b(A_{\rm mid})$. Gauss alone can miss this error. |
| BS | Replace the first and second B coefficients $(1,1)$ by $(1/2,3/2)$ in units of the original kick. | Each changed impulse must miss $K_6$ by more than $10^{-7}$. The final state must stay within $3\times10^{-12}$ of clean $C_1$. Check the two signed errors below. |
| X, Y, Z separately | Reverse $-qQ_a$ on the first visit to just that axis. Keep the second visit normal. | Peak difference in that $E_a$ above $10^{-7}$, for each of the three runs. The signed change relative to clean $C_1$ is $+2qQ_a$ from the first visit. |
| S2 | Skip only the on-site phase of the second amplitude in S. | Peak difference in the second amplitude above $10^{-8}$ after the complete step. |
| P | Omit only the trailing P. | Peak difference in $A$ above $10^{-7}$. |

For B and the axis flips, require the infinity norm of the **signed residual** against the formulas above to be below $3\times10^{-11}$. Use $A_{\rm mid}$ and the first-visit $Q_a$ from the reference. These impulses cannot change intermediate matter through $E$ before the last P. For S2, the remaining axis maps are unitary on the second component at fixed $A$. The entry-to-exit activity bound gives a final peak of at least $10^{-6}/\sqrt V$ in exact arithmetic. For P, the missing last update was itself measured in the activity check. The margins test reachability. They do not replace running the altered implementations. Each of B, X, Y, Z, S2 and P must also violate the ordinary first-step state limit by its specified component. The component thresholds imply this automatically.

**Compensating error BS.** On the same coarse level compare the two mutant increments $\Delta_i^{\rm BS}$ with the clean increments $\Delta_i$. The two intended changes cancel in the total impulse. For a passing clean first step, show that the ordinary endpoint test would miss this edit. For each $i$ require both

$$
\lVert\Delta_i^{\rm BS}-K_6\rVert_\infty\gt10^{-7} \qquad
\lVert(\Delta_i^{\rm BS}-\Delta_i)-s_i K_6/2\rVert_\infty\lt3\times10^{-11} \qquad
(s_1,s_2)=(-1,+1).
$$

Require $d(C_1^{\rm BS},C_1)\lt3\times10^{-12}$. Always record $d(C_1^{\rm BS},R_{12,1})$ as well. If the clean coarse first-step error is below $3\times10^{-12}$, the BS endpoint must **also** pass that same strict limit against $R_{12,1}$. Agreement with clean alone cannot establish this. If the clean first step already fails, retain that failure and make no claim of ordinary insensitivity. The added stage tests must detect the fault. Its ideal peak signal exceeds $6.25\times10^{-6}$ by the force activity rule. Failing any of these witness requirements invalidates the control.

**Reader challenges.** Before crediting any clean result, the independent reader must show on throwaway copies of each actual case that it rejects a missing reference, one changed input byte, a swapped case and a missing level. Continue with single changes to saved numerical arrays, using a distinct copy per change. Test the metric in isolation after the integrity screen and log the value that crossed its threshold.

- Add $10^{-5}$ to one electric link in $C$ at $n=1$. The first-step, trajectory and Gauss limits must each reject it. Separately edit $C$ at $n=3$ and at $n=6$. Each edit must trip the trajectory and Gauss limits while leaving the first-step value unchanged.
- Make the same link edit to $R_{16}$ alone at $n=3$. The reference gap must invalidate the case. Leave $R_{12}$ untouched.
- Challenge all 11 stored first-step stages at each level, once per stage on separate copies after the integrity screen. For B1 and B2 add $10^{-5}$ to one electric link immediately after the selected B. Require rejection by both the corresponding increment and stage-state checks. The opposite increment must stay unchanged.
- For each of the other nine stages add $10^{-5}$ to the real part of the second amplitude at the origin **only in that stage's snapshot**. The state comparison must flag that stage. Check its individual discrepancy and the maximum. All other stage discrepancies, both B increments and ordinary full-step readouts must stay unchanged. These 33 independent edits per case test the reader, without propagating edits or changing the ordinary saved states.
- Add $10^{-5}$ to one real potential in the saved return and, separately, in a gauged state. The respective return and gauge tests must reject.
- Multiply the two matter components in one non-initial candidate snapshot by $1.001$. The norm test must reject.
- In the reader's separate numeric rule tests, challenge both inclusive ratio endpoints, the floor, zero denominators, single-level misses, inactive controls, absent entries, nonfinite summaries and conflicting outcomes. These scalar tests do not count as runs of the seven solver mutants.

Use the positive $X$ link at the origin for link edits. Use the coarse level except for the three-level trace challenges. Use the first evolved coarse snapshot for gauge and norm edits. Never write these changes into the retained raw record. If the intact diagnostic already fails, retain that failure. Verify the signed change against the saved original and require the edited metric to reject as well. If the fixed edit masks a pre-existing failure, mark the challenge inconclusive and the case invalid. Do not select a different sign or location. A missing demonstration blocks a positive claim.

## 7. Verdict for one case and for the pair

Retain every reason supported by available measurements even if a higher-priority one applies. When a record is incomplete, report the missing data and all still-computable failed bounds. The incomplete record can never pass. Apply the following ordered rules to **one case** first. Then take the worse of the two case verdicts in each phase, in this same order.

1. **INVALID.** Missing, corrupted or mislabelled evidence, a specification or schedule mismatch, failed eligibility, an invalid reference, a failed mutation witness, or an ineffective or missing reader challenge. A nonfinite value, a numerical breakdown or an interruption invalidates the comparison. Log the incident. Never impute missing values or accept a shorter prefix.
2. **FAIL.** With valid evidence, any missed candidate bound, any out-of-range resolved ratio, or a coarse discrepancy exceeding the allowed cutoff in section 5.3.
3. **INCONCLUSIVE.** All other required tests hold but at least one ratio is unresolved. Retain the grid, level and raw values.
4. **PASS.** This case meets all required limits, all controls demonstrate sensitivity and all three candidate ratios are resolved in range. A phase passes only if both cases pass.

The D pair qualifies only the measurement procedure. An unresolved or invalid C case cannot be promoted by D results. One failed level dominates an unresolved ratio. One invalid case dominates the aggregate, with any separate failure still shown. The [decision checker](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/protocol/05_VERDICT.py#L1) operates on structured summaries. The [reader](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/grade.py#L70-L122) derives those summaries from stored evidence. Synthetic tests exercise decision branches in isolation. Final grading requires raw evidence and independent review.

**Summary contract.** Use one record per tag with its exact case hash. For each lower eligibility bound use the smallest applicable peak, for each upper bound the largest value over all required entries. In each level store the maxima in section 5.2 as `first`, `stages`, `b1`, `b2`, `track`, `reverse`, `gauge`, `gauss` and `norm` respectively, plus the eligibility value `gauge0`, $e_m$ and the four snapshot counts. Retain $d_6,d_{12}$ as `state_diff`. For each mutant store the specified component gap and, where required, the absolute peak of the signed residual. For BS keep the two gaps, both residuals and both endpoint distances separately (`endpoint` to clean and `reference` to the reference). A receipt can be true only after verification of the corresponding evidence, including stage matching, the reference refinement report and every reader challenge. The [synthetic examples](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/protocol/06_TEST_DECISIONS.py#L1) give the exact keys. A record of Boolean flags alone provides no such evidence.

## 8. Source, execution and evidence

### Proposed source revision

The solver and reproduction materials belong in the author's repository under [admission term 5](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20368182). The proposed `torus-physics` commit is `34e981366ec986c23cc4b737028957258147e8a0`. Require this commit to be publicly readable before registration. The code links below identify its contents. Check the [source inventories](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/source_pins.json#L1) against these SHA-256 digests of the generated `CODE.sha256` files.

```text
design   0758ca31a1ed96014fd63e820dc829ae8c13cb08a134603d085f7429d10e3118
primary  5389b8af43bfd014cf79e4684c3630b62d93ecaf8551b9068ee8810278b35c3c
```

The inventory includes phase, two selected inputs, full static table, solver, observation copies, seven individual patches, reference, reader and decision rules. The primary loader substitutes only the two case labels and their digests in the standalone input loader. The assessed `m12.py` is identical for both pairs. The Git commit also fixes the [staging program](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/prepare.py#L38-L99) and the [D-only replay](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/reproduce.py#L56-L69).

| Quantity | Implementation | Cross-check |
| --- | --- | --- |
| Density, divergence, Gauss constraint and energy | [Field operations](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12/m12.py#L17-L42) and [functionals](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12/m12.py#L67-L76) | [Direct sums from stored fields](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/measure.py#L151-L224) |
| Plaquettes and both B impulses | [Force](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12/m12.py#L33-L42) and [two additions](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12/m12.py#L116-L128) | [Four-edge scatter](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/taylor.py#L71-L90) and [separate differences](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/measure.py#L292-L320) |
| Hopping and integrated current | [FFT and circulating current](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12/m12.py#L78-L104) | [Direct series and integrated polynomial](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/taylor.py#L93-L126) |
| Eleven-stage composition | [Normal step](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12/m12.py#L106-L130), [observation and driver](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/candidate.py#L35-L114) and [fault edits](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/build_variants.py#L12-L37) | [Ordered reference](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/taylor.py#L134-L188) and [array checks](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/integrity.py#L108-L175) |
| Returns, gauge and refinement | [Trajectory](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/measure.py#L235-L291) and [refinement](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/measure.py#L401-L452) | [Endpoint recomputation](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/grade.py#L124-L163) |
| Sensitivity and verdict | [Signed controls](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/measure.py#L453-L520), [reader edits](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/measure.py#L571) and [rule mutations](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/protocol/07_TEST_MUTATIONS.py#L1) | [Evidence checks](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/grade.py#L40-L122), [partial records](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/partial.py#L1) and [spectral audit](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/audit_eigen.py#L551) |

### Reproducible development checks

Use the environment in section 4, with round-to-nearest on a little-endian CPU. From the pinned repository root, the first command verifies the two byte inventories in memory. The second runs D4 and D5 only in a fresh directory outside the checkout.

```sh
python3 -IB openwave/m12_2/prepare.py inventory
python3 -IB openwave/m12_2/reproduce.py ../m12-design
```

The [replay instructions](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/README.md#L5) distinguish the numerical verdict from an exact comparison with 38 recorded NPZ hashes. The latter is specific to the recorded environment. Both design cases passed the measurement checks, including seven injected faults per case. On D4, the distance $d$ between the clean and altered endpoints was below $3\times10^{-17}$ for the compensating fault. Its first impulse missed the reference by more than $0.0269$. The registration version also restores the full set of 699 static and synthetic checks across four labels. The original D-only rehearsal used 549. The solver, D input bytes, seven fault edits and decision thresholds are unchanged. Static checks do not advance either primary state.

The development work used separate AI-assisted implementation contexts. The Taylor calculation was written from the equations, data and storage contract without the FFT implementation or target outputs. The reader used the protocol and decision rules. The extra audit uses Hermitian line diagonalization and eight-node Gaussian quadrature. These calculations share a machine and NumPy. Their agreement cannot establish independent laboratory replication.

### Primary procedure after registration

These are instructions for a later execution by the author. All three conditions in section 1 must hold first. Keep a dated access log, preserve the original development records including failed pilots, and use distinct output directories. If the design changes, retain the previous version and reason, repeat qualification on D and register the revision before any primary run. After merge, amendments are dated additions.

1. Independently verify the accepted OpenWave commit, including the registration files, and the public solver revision. With `ACCEPTED` set to the full OpenWave commit ID, stage a new directory from the pinned solver root using `python3 -IB openwave/m12_2/prepare.py primary ../m12-primary --accepted-at "$ACCEPTED"`. This offline option records the supplied ID. It cannot verify acceptance. Check the printed SHA-256 against the primary digest above and take `PIN` from this document.
2. In that new directory use `python3 -IB trial/run.py collect record "$PIN"` once. The [driver](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/run.py#L83-L143) saves the input and environment checks and seals the two producers separately before comparison. Preserve both manifests. Record the SHA-256 of `record/handoff.json` in the access log before any comparison and set `HANDOFF` to that digest.
3. In the same directory use `python3 -IB trial/run.py assess analysis "$PIN" record "$HANDOFF"` once. The [assessment](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/run.py#L200-L216) rechecks the handoff. Verify the [storage contract](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34e981366ec986c23cc4b737028957258147e8a0/openwave/m12_2/src/FORMAT.md#L1), case labels, counts and seals. Preserve `analysis/verdict.json` and each case record, or the incident log and all surviving evidence on an interruption. Only D has an additional standalone repeat. Never restart a failed primary arm to replace a result.

### Close-out

Keep all integer input bytes, step indices, lossless numerical arrays, signed diagnostics with peak locations, source diffs, control traces, individual reader edits, stdout, stderr, exit codes and a separately anchored manifest. Never publish credentials, hostnames or absolute local paths. Preserve the earlier code and input commit when publishing the later run record at a separate immutable commit in the author's repository.

A second auditor must try to refute the findings with a different calculation, check the actual states, reproduce failure paths and account for each claimed number. Record the method, discrepancies, corrections and per-claim `CONFIRMED`, `REFUTED` or `QUALIFIED` outcomes. Keep these separate from the four numerical verdicts. Withhold a disputed claim and report the discrepancy. Never adjust thresholds against C.

The results submission must include a [method note](../../../../../dev_docs/METHOD_NOTE.md), dated evidence links, a small offline reproducer for the headline discrepancies and verdict, and a validation receipt. Record the task, UTC time, revisions, machine class, interpreter, libraries, commands, exit codes, elapsed times, log names, comparison counts and maximum relative difference with location per regenerated file. State missing comparisons and the exact outcome, including negative findings. Apply the [column rules](../m12_roadmap.md#conventions), [adversarial audit](../../../../../AI_HYGIENE.md) and [review standards](../../../../../dev_docs/PR_REVIEW_STANDARDS.md).
