# M5.60: the held ladder of two rings again: a hold accepted by its response, on the lowest branch

> Opened 2026-11-27 from the author's answer to the results of [M5.57](m5_57_task_details.md) on discussion #186 ([discussioncomment-19938140](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-19938140), 2026-11-27 01:49 UTC). Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md).

**Folded into [M5.62](m5_62_task_details.md) on 2026-11-28 as its part D; staged on 2026-11-29 after the author confirmed the part (label D1 of [discussioncomment-19992806](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-19992806), 2026-11-29 05:40 UTC).** This document is the plan of part D; its findings are written here.

## TASK PLANNING (2026-11-29; staged: the words are frozen before any run)

### The ask, as recorded on 2026-11-27

**Scope.** [M5.57](m5_57_task_details.md) closed with neither of the author's two predictions scored: the control of its hold (C5) was not met, so no held ladder ran, and the free pair on larger boxes carried no label. The author's answer asks for the two rings:

| # | What the answer asks | On record on OpenWave |
| --- | --- | --- |
| 1 | The same line moment $D'$ as the hold, with a changed acceptance rule: a held $E(d)$ is valid if (i) each held state is stationary under the constraint, (ii) the fitted separation is a monotone, reproducible function of the target, (iii) release returns to the free state | M5.57 § 10: held at 1.0 and 2.0, one ring met its moment with the fitted center at 0.851 and 1.683; both releases back on the free ring's energy and center |
| 2 | The control repeated with the ring moved along its normal, which is the geometry of the ladder, and on the pair, scored on (i) to (iii) | M5.57 § 10: the control moved the ring in its own plane only |
| 3 | The energy read against the fitted separation, not against the target | M5.57 § 4 already takes the reader's separation as the abscissa, with $D'$ printed beside |
| 4 | If the response is not monotone along the normal, a smaller $g_0$ (0.1 as an example) | Every read of M5.57 used $g_0 = 0.2$ |
| 5 | The held ladder run "on the lowest-energy (possibly turned) branch" | M5.57 §§ 11 and 12: ends with a turned ring lie below the coaxial ones on half-boxes 24 and 30 at spacing 0.5; F375 on half-box 18 at spacing 0.375 holds both rings turned 36° |
| 6 | The free pair scored for OW57-1 on the lowest converged end found on each box, with the orientation angle reported | M5.57 § 3 counts a box only when its two starts end alike |

The author's words on the hold, quoted: "a held E(d) is valid if (i) each held state is stationary under the constraint, (ii) the fitted separation is a monotone, reproducible function of the target (your control gives 0.851 and 1.683 for targets 1 and 2: a reproducible 85 % response), and (iii) release returns to the free state. E is then read against the fitted separation, not against the target. Please repeat the control with the ring moved along its normal (the ladder's geometry) and on the pair, and score it on (i)-(iii). If the response is not monotone along the normal, a smaller g0 (for example 0.1) concentrates the weight on the core and should bring the moment closer to the fitted line". The author sets aside a hold on the fitted centers, as not differentiable through the fit, and agrees with avoiding the degree moment.

**What the answer states about the record (the author's reading; evidence, not resolution).** On the coaxial ends the free separation over the box width reads 0.709, 0.687 and 0.678 on half-boxes 18, 24 and 30, which the author reads as the pattern OW57-1 predicted, unscored under the frozen rule of M5.57. On the turned ring: relative orientation is a collective coordinate of the pair with its own potential, as for two Skyrmions, so the coaxial branch need not be the lowest. Neither statement was tested on OpenWave.

**The confirmation (2026-11-29).** Label D1, quoted: "Confirmed: two held rings on the lowest branch, with the acceptance rule of 27 Nov." Label D2 struck the pinned half-lines of [M5.53](m5_53_task_details.md): they are not in this part.

**Nothing of M5.57 is scored again.** The ends of M5.57 keep the words its frozen plan gave them. The rules below apply to the rows of this part only.

### What this part runs, and what it leaves out

Part D runs, on half-box 18 at spacings 0.5 and 0.375 with the action and far field of M5.57 § 1: a search for the lowest free branch at each spacing (§ 4); the controls of the hold in the geometry of use, one ring moved along its normal and the pair on its branch (§ 3); and the held ladders on the lowest branch, read against the fitted separation (§ 5), with OW57-2 scored by § 8. The hold is run at $g_0 = 0.2$ only: at plan time the smaller $g_0$ offered by the author failed two fixed-field controls of the instrument (fact 3), so no branch at 0.1 is staged (question 1 of § 10). **OW57-1 is not scored by this part** (§ 8, question 3 of § 10): D1 names the held rings, and every free end of the larger boxes is on record, so no blind score of it is available. It reports words; no cell of [`MODELS.md`](../../../../../MODELS.md) changes by this plan.

**The seven items left open by the stub, and where each is settled.**

| # | Item | Settled In |
| --- | --- | --- |
| 1 | The three clauses as numbers | § 2 |
| 2 | Monotone and far from one; not monotone at $g_0 = 0.2$ | § 2 (the gain), § 3 (no ladder at that spacing; fact 3 on the smaller $g_0$) |
| 3 | What a curve against the fitted separation bounds | § 6 |
| 4 | The transverse drift | § 2 (DRIFT) |
| 5 | The lowest branch | § 4 |
| 6 | The free pair on larger boxes for OW57-1 | § 8: out of this part |
| 7 | The faults of the plan of M5.57 | § 11 |

**At plan time**, with code written for this plan and kept out of the repository, only synthetic fields were read: rings built by `ring_field` of [`m5_51_reads.py`](../scripts/m5_51_reads.py) with the δ term of `constructed_pair` of [`m5_56_turn.py`](../scripts/m5_56_turn.py) (the core width scaled by evaluating the ring on scaled coordinates), pairs built the same way, on grids of half-box 9 and 12 at spacings 0.5 and 0.375 and of half-box 18 at 0.5, read by `dprime` of [`m5_57_hold.py`](../scripts/m5_57_hold.py), its one-ring form along a chosen axis, and `two_ring_reader` of `m5_56_turn.py`. No stored field was opened. Numbers of stored ends below are quoted from the tracked summaries and documents of M5.56 and M5.57, and in one place (fact 8) from the scalar entries of a local chain record of M5.57. No descent step of any kind was run. Numbers so obtained are marked "at plan time, on synthetic fields".

**What the plan-time reads changed.**

| # | Fact | Rule |
| --- | --- | --- |
| 1 | **The fit is the accurate coordinate** (synthetic). A ring of radius 2.95 with its normal along x, moved along its normal by $h/8$ over two cells: the fitted center is within 0.0037 of the true one at $h = 0.5$ and within 0.0016 at $h = 0.375$, the transverse components under $10^{-11}$, every fitted step positive (0.0602 to 0.0658 against 0.0625 at $h = 0.5$). A pair with normals along x, moved apart from 20 to 21 by 0.125 at $h = 0.5$: the fitted separation within 0.0075, every step positive (least 0.120) | the fitted separation is the abscissa (§ 5); the fit error is taken as 0.004 for one ring and 0.0075 for the pair, and the bound of (ii-b) in § 2 is 0.01 |
| 2 | **The moment carries a lattice term along the normal** (synthetic). A pair of core width 1.5 at the centers of M5.56 row 30 reproduces three published reads of that end (weight per half 42.35 against 40.47, $D' - s$ = +0.0095 against +0.0086, weight per half 2.90 against 2.96 at $g_0 = 0.1$; M5.57 § 1), so width 1.5 stands for the relaxed core. On one ring moved along its normal at $g_0 = 0.2$, $h = 0.5$: $\lvert D'_1 - c \rvert$ reaches 0.039 at width 1.4 and 0.095 at width 1.0, and is under $2 \times 10^{-4}$ when the center sits at a multiple of $h/2$; the local slope $\mathrm{d}D'_1 / \mathrm{d}c$ runs from 0.58 to 1.47 (width 1.4) and from 0.125 to 2.41 (width 1.0), least on a node plane and largest midway between two. At $h = 0.375$: 0.92 to 1.08 (width 1.4), 0.50 to 1.58 (width 1.0) | the targets of the controls and the ladder put each ring midway between node planes (§§ 3 and 5): there a rigid move still reads a gain of 1 and the hold holds the center most stiffly; $D'$ is never the abscissa |
| 3 | **The smaller $g_0$ fails two controls of the instrument** (synthetic). At $g_0 = 0.1$: on the ring turned 36° moved along x by $h/4$ over two cells, $\lvert D'_1 - c_x \rvert$ reaches 0.075 at $h = 0.5$ and 0.115 at $h = 0.375$, over the bound 0.06 of C6 (b) (0.047 and 0.0043 at $g_0 = 0.2$); on the width-1.5 pair at row 30's centers, $D' - s = +0.107$, over the bound 0.05 of C1 on row 30 (+0.0095 at 0.2). Along the normal the least slope is 0.000 at $h = 0.5$ for widths 0.7 and 1.0 (0.001 at 1.4): the moment stays on a node plane while the ring moves a quarter cell. The weight at $g_0 = 0.1$ depends on the sub-cell offset: 14.8 node-equivalents with the center on a node plane and 0.08 midway (width 1.0), 20.9 and 2.8 (width 1.5) | no branch at $g_0 = 0.1$: a branch whose controls fail on fixed fields can never be entered and met; a failure of clause (ii) at 0.2 means no ladder at that spacing (§ 3); question 1 of § 10 puts the numbers to the author |
| 4 | **The response reader can return failure** (synthetic). A ring at the origin with its normal along x and one node at $(7, 0, 0)$, $(8, 0, 0)$ or $(9, 0, 0)$ set to $\tfrac{1+\delta}{3} \mathbb{1}$: $D'_1$ reads 0.243, 0.278, 0.313 while the fitted center stays at 0 (to $10^{-13}$): the gain of § 2 reads 0.000 | the failing input of clause (ii) and of C6 |
| 5 | **On a turned ring the moment still reads the center's x** (synthetic). A ring with its normal 36° from x in the x-y plane, moved along x by $h/4$ over two cells: $\lvert D'_1 - c_x \rvert \le 0.047$ at $h = 0.5$ and $0.0043$ at $h = 0.375$, the fit within 0.0005, the fitted normal 35.99° to 36.02° | on a turned branch the hold and the gain are read as on a coaxial one (§ 4) |
| 6 | **The record of M5.57's C5 read by the clauses of § 2** (published numbers, [`m5_57_summary.json`](../data/m5_57_summary.json); not a score): gains 0.851 and 0.832, so (ii-a) would be met in that geometry; the releases (rows 10 and 11) ended CONVERGED by `gtol` back on row 22 within $1.4 \times 10^{-11}$ and $1.9 \times 10^{-11}$ in U, $8 \times 10^{-5}$ in the center, $R_L$ 2.93905 against 2.9391, the normal within 0.01° of $\hat y$, so (iii) would be met; their second step agreed in U to $1.5 \times 10^{-9}$ and failed only on the $D'$ clause ($7.8 \times 10^{-4}$ and $2.2 \times 10^{-4}$). The held end at 1.0 ended ABNORMAL after three restarts at a gate of $3.4 \times 10^{-6}$ with its second step met: under § 1 it would get a K5 and read CONVERGED (d) or STALLED by that K5, which did not run, so (i) is undecided there. The transverse drift 0.118 and 0.128 reads DRIFT | clause (d) of the end rules and its K5 (§ 1); the second step of a chain with no hold leaves out the $D'$ clause (§ 1) |
| 7 | **On H2 the one-ring reference is not the lowest state on record.** M5.56 § 23 (rows S27 and S29, a supplement with no score) reached U 19.532198, 0.0251 under row 24 (19.557304), the normal 51.7° off, from turned starts | the rule FELL of § 3, which keeps such a fall from reading as a failure of the hold |
| 8 | **The merged reference at 0.375 has no second step met.** R375m, the end of M375's K5 relaxation in M5.57, is CONVERGED by `gtol` at 504 iterations, U within $5.0 \times 10^{-12}$ relative of M375 (M5.57 § 12); its second step, read by the M5.57 code against its own noised start, failed on U ($3.1 \times 10^{-4}$) and $\mu_{\mathrm{free}}$ (0.005 against 0.003) (the local chain record). M5.57 § 15 item 12 withholds $M_c$ at 0.375 on a reference not CONVERGED with its second step met | row 5 relaxes R375m again without noise to read its second step, and row 6 is its K5 (§§ 4 and 7) |

**Limits, stated before the run.** (1) Static states of one action, one descent per chain; no dynamics. (2) δ = 0.05 and half-box 18 only, closed boxes with faces held at the far field of $d_0 = 14$. (3) The hold, its moment and its strength are the plan's (M5.57 § 7), not states of the action. (4) Two spacings give a trend, not a limit $h \to 0$. (5) A held state is a minimum at a level of $D'$, not at a fitted separation (§ 6); the contact maximum is the largest of the least energies found on the levels, read as found, never a bound. (6) The lowest branch is the lowest end found from the starts of § 4, not a proven global minimum. (7) The merged references are the record's ends (M5.56 row 33, and at 0.375 R375m); no lower merged state is searched for. (8) Nothing here reads an exchange sign, a spin or a statistics. (9) $E_{\min}$, $D'$ of the free end and the free end itself belong to the state that half-box 18's faces set (M5.57 limit 9). (10) The synthetic width 1.5 matches three reads of row 30; it is not the relaxed field, and facts 2 and 3 are reads of synthetic rings.

**Definition of done.** C0 and the fixed-field controls met, or reported with the exact failing check; every row of § 7 ended by the rules of § 1, cut, or "not run" with the rule that stopped it; every word of §§ 2 to 5 given or "no label" with the rule that withheld it; OW57-2 scored by § 8 and the expectations of § 9 scored; findings that embed the gains of C7 and C8, U against the fitted separation for both ladders at both spacings with $D'$ and the orientation angle beside, and the branch search; a numbers check on a different model recomputing every word from the summary JSON; an adversarial audit with its own code on the stored ends; the doc checker and the roadmap linter clean.

**Gating.** As part D of [M5.62](m5_62_task_details.md): the author's confirmation (met on 2026-11-29), this plan with its audit, and the user's one go for parts A, D, E and C. The questions of § 10 reach the author in the one post that the coordinating session writes for all parts of M5.62 before the go; the go waits for the author's answer to that post, or for the user's ruling to run on the defaults (the gating of M5.62); each question carries the default the run takes. No rule of §§ 1 to 8 changes after the go; an answer of the author that changes a rule is folded in a dated amendment before the go.

### 1. The action, the moments, the readers, the hold and the end rules

**The action and the far field** are those of M5.57 § 1, unchanged: M5.51's action with the midpoint weight at δ = 0.05, $\kappa = v = L_V = 1$, $L_1 = 0$, faces held at $M_{0\delta}^{(2)}$ with $d_0 = 14$; grids P (half-box 18, spacing 0.5, $73^3$), P375 (half-box 18, 0.375, $97^3$), H1 (half-box 12, 0.5, $49^3$) and H2 (half-box 12, 0.375, $65^3$, the grid of M5.56 row 24).

**The pair moment $D'$** is that of M5.57 § 1, with $g_0 = 0.2$, its regime (the share of the weight within 1.5 of the large low-gap components at least 0.99, read as one share over all inner nodes, the per-half shares printed, the reading of record of M5.57 § 15 item 1; $\lambda_2 - \lambda_3 \ge 0.1$ where $w \gt 10^{-6}$) and its error budget. **The one-ring moment along a direction** $\hat\nu$, new code that generalizes `dprime(one=True)` from $\hat x$ to $\hat\nu$:

```math
w = \exp\big( -g_{12}^2 / g_0^2 \big) , \qquad D'_\nu = \frac{\sum_{\mathrm{in}} (x \cdot \hat\nu) w}{\sum_{\mathrm{in}} w} , \qquad D' = \frac{\sum_{+} \lvert x_1 \rvert w}{\sum_{+} w} + \frac{\sum_{-} \lvert x_1 \rvert w}{\sum_{-} w}
```

with $\sum_{\mathrm{in}}$ over the inner nodes, $\sum_\pm$ over the inner nodes of each half and $x_1$ the x coordinate. $\hat\nu$ is the free ring's fitted normal, replaced by the nearest box axis when within 1° of it (M5.56 row 22 reads its normal along $\hat y$).

**The fitted coordinates.** The two-ring reader of M5.56 § 2 (`two_ring_reader`, unchanged) gives each ring's center $c_k$, normal $\hat\nu_k$ and radius $R_{L,k}$ (ring 1 at $c_x \gt 0$), and the pair word (TWO RINGS, ONE OBJECT, neither). The readers of this part:

```math
s = \lVert c_1 - c_2 \rVert , \qquad s_x = c_{1,x} - c_{2,x} , \qquad \theta_k = \angle\big( \hat\nu_k, \hat x \big) , \qquad \Delta_{\perp,k} = \big\lVert (c_k - c_k^{\mathrm{ref}}) - \big( (c_k - c_k^{\mathrm{ref}}) \cdot \hat e \big) \hat e \big\rVert
```

$\theta_k$ is the angle between the line of the normal and $\hat x$ (0° to 90°); $\hat e$ is the direction of the push ($\hat\nu$ for one ring, $\hat x$ for the pair) and $c_k^{\mathrm{ref}}$ the center on the free end. For one ring the fitted coordinate is $c \cdot \hat\nu$.

**The gain** of a step between two held states (or the free end and a held state) ordered by target:

```math
\gamma_k = \frac{(c_k - c_{k-1}) \cdot \hat\nu}{a_k - a_{k-1}} \quad \text{(one ring)} , \qquad \gamma_k = \frac{s_k - s_{k-1}}{t_k - t_{k-1}} \quad \text{(the pair)}
```

with $a$ and $t$ the targets, and the free end taking its own $D'_\nu$ or $D'$ as its target. A rigid move reads $\gamma = 1$ within 0.02 when both ends put each ring at a multiple of $h/2$ (facts 1 and 2).

**The hold** is that of M5.57 § 1, unchanged: $E_\mu = U + \tfrac{\mu}{2} (D' - d)^2$ (or $D'_\nu$), $f = \mu (d - D')$, the step identity $T_k$, μ = 20 except on the rows of C9 (μ = 1).

**The end rules (every chain of this part).** The optimizer, the gate G, the stops and saved fields, the minor torque, the noise draw and the launcher are those of M5.57 § 1. The restarts and rules (a) to (c) are stated as `run` and `converged` of [`m5_57_relax.py`](../scripts/m5_57_relax.py) apply them; rule (d), the second step of a chain with no hold, and the K5 queue are new code, checked by C0.

| Rule | Value |
| --- | --- |
| Restarts (as coded) | an end by an abnormal line search or by the relative-reduction test, whether or not the gate is met, is restarted from its last iterate with a fresh memory while fewer than three restarts have been made, unless the last restart was at this same iteration and this end is abnormal (a restart that took no step ends the restarts on an abnormal end; a relative-reduction end at the same iteration is restarted again). Each restart is logged. The relative-reduction message is recognized in both spellings of the optimizer (M5.57 § 15, item 8) |
| CONVERGED (a) | the end by `gtol`, with the gate and the minor torque met |
| CONVERGED (b) | two major stops at least 5000 iterations apart within the bars of M5.57 § 1, rule (b), with the gate and the torque met |
| CONVERGED (c) (as coded) | the last end by the relative-reduction test, at least one restart made, the end that triggered the last restart also by the relative-reduction test, $G \le 10^{-5}$, the second step met, the gate and the torque met |
| CONVERGED (d) (new code) | the last end by an abnormal line search after the restarts, $G \le 10^{-5}$, the second step met, the torque met, and K5 met. What it would wrongly pass: a chain stalled by rounding on a slow mode under the second-step bars, which K5 relaxes again and returns within those bars; the gate floor $10^{-5}$ is its other guard |
| STALLED | an end after the restarts, under the iteration cap, that meets none of (a) to (d); no word, not in hold |
| CAPPED | the iteration cap; CUT when stopped by the wall cap of the task (§ 12) |
| DIED | a process that died twice without a record (the launcher relaunches once) |
| The second step | as M5.57 § 1; on a chain with no hold (a free row, a release, a K5) the $D'$ clause is left out and $D'$ is printed (fact 6) |
| K5 | as M5.57 § 1, noise seed $62700 + n$. It runs on every end of a row that § 7 names for it and on every end that would be CONVERGED (d) if K5 were met, whatever the end's word. **A K5 relaxation is judged by (a) to (c) only:** (d) is not open to it and no K5 is run on a K5; a K5 relaxation that ends STALLED reads "K5 not met (stalled)", one that ends CAPPED "K5 not met (capped)" |
| Caps | 30000 iterations for the free rows 1 to 4, 10000 for every other row, a release or a K5; a resume counts against the same cap; no wall cap per row |
| Noise | $10^{-4}$ normal draws on each free component, `numpy.random.default_rng(62400 + n)`, n the row number of § 7, one array over the free nodes in C order; a continuation rung, a refinement start and the starts of rows 3 and 5 get none |
| In hold | a held row that is CONVERGED (a) to (d), its second step met, its moment in regime |

### 2. The acceptance of a hold, as numbers

The author's three clauses, each with its read, its pass, an input that fails it, and its basis. They are read on the controls C7 and C8 (§ 3) and, where named, on the ladder (§ 5).

| Clause | Read | Pass | An Input That Fails It | Basis |
| --- | --- | --- | --- | --- |
| (i) stationary under the constraint | the end word of § 1 on each held row | every held row read by the control in hold | an end CAPPED or STALLED; the end of M5.57's C5 at 1.0 if its K5 were not met (fact 6) | the gate of M5.50 and M5.57 with its floor; clause (d) with K5 |
| (ii-a) monotone | $\gamma_k$ over the free end and the held ends of one start type, ordered by target | $\gamma_k \ge 0.2$ at every step | a hold met by the weight alone: fact 4 reads $\gamma = 0.000$ | the plan's choice: under the record's in-plane 0.83; on the smallest step of C7 (half a cell at $h = 0.375$, 0.1875) it asks a move of 0.0375, nine times the one-ring fit error of fact 1, and on the smallest step of C8 (0.375) a move of 0.075, ten times the pair's |
| (ii-b) reproducible | the two start types at each target of the control (§ 3) | both in hold, the fitted coordinate ($c \cdot \hat\nu$, or s) within 0.01, U within $10^{-6}$ relative, the same pair word, every normal within 2° | two held states at one target, as a continuation and a moved copy that land on a coaxial and a turned pair | 0.01 is 2.5 times the one-ring fit error (0.004) and 1.3 times the pair's (0.0075) of fact 1; $10^{-6}$ is the K5 bar of M5.57 |
| (iii) release returns to the free state | each release row: the held end relaxed with no hold | CONVERGED (a) to (d); U within $10^{-6}$ relative of the free end; one ring: center within 0.05 of the free end's, $R_L$ within 0.02, normal within 2°; the pair: TWO RINGS, s within 0.01, each normal within 2° of the free end's | the release run with the hold left on (it stays at the target, M5.57's C8) | M5.57's C5 and C8 bounds |

**Monotone and far from one.** The author accepts a gain away from 1 and the fitted separation as the abscissa, so (ii-a) asks only $\gamma_k \ge 0.2$; the gains are printed per step. A gain between 0.2 and 1 means the ladder's targets move the rings less than they move the moment, so the closest approach reached is printed beside every ladder (§ 5).

**Reproducible.** The plan reads it as the same held state reached from two different starts at each target (question 2 of § 10). The author's own example, "a reproducible 85 % response", is printed as the spread of $\gamma_k$ over the steps; no bound is put on it.

**The transverse drift.** $\Delta_{\perp,k}$ of § 1 on every held state of C7, C8 and the ladders. Word: **DRIFT** when it exceeds 0.1 (the plan's choice; the bound of M5.57's C5, about seven times the difference of 0.015 between two fits of the same end there). DRIFT withholds nothing: the author's clauses do not name it, and on the pair a relative transverse offset $\delta_\perp$ of the two centers changes s by about $\delta_\perp^2 / 2 s_x$, under 0.005 for drifts of at most 0.13 per ring and $s \ge 8$. The abscissa s is the full distance of the centers, so a drift cannot hide in it.

### 3. The controls

Each control has a try cap of three (between tries only an input or a defect of a script may change, never a threshold of this plan, each change logged). **One rule for every control: a control not met means no read from the instrument it guards**, as stated per control.

| Control | Input, Node Set And Formula | The Answer It Must Return | An Input That Fails It | What A Failure Withholds |
| --- | --- | --- | --- | --- |
| C0, the end rules and the queue | the first step after the go, before any row: toy chains on synthetic fields on $33^3$ grids that no row uses, one driven to each end type (`gtol`, the relative-reduction test, an abnormal line search with and without a step after its restart, the iteration cap), with a K5 on the abnormal one; the launcher on a mock queue holding "not run" records | each end classified by § 1 as coded, (d) given only with its K5 met, no K5 of a K5; the launcher reaps, relaunches once, treats a "not run" record as an end and writes the end file | a classifier that knows one spelling of the relative-reduction message (M5.57 § 15, item 8) | no row runs |
| C1 to C4 | M5.57's C1 to C4 (the known answers of $D'$, its gradient, the smooth hold, the degree read), unchanged, at $g_0 = 0.2$ | as M5.57 § 2 (met there at the first try) | as M5.57 § 2 | C1 to C3: no held chain; C4: $D$ is not read |
| C5, the two-ring reader | M5.57's C9 (M5.56's C6 and C17 pair part), unchanged | as there | as there | no pair word, so no held chain |
| C6, the response reader | (a) fact 1 rebuilt: the synthetic ring (width 1.0) moved along its normal by $h/8$ over two cells on H1 and H2, and the pair moved apart from 20 to 21 by 0.125 on P; (b) fact 5's turned ring at $c_x = 0$ to $2h$ by $h/4$ on H1 and H2; (c) fact 4's isotropic nodes. Read: the fit, $D'_1$ along x, $\gamma$ between the positions at multiples of $h/2$, at $g_0 = 0.2$ | (a) fitted center within 0.01, transverse under $10^{-6}$, fitted separation within 0.01; $D'_1$ within $10^{-3}$ of c at every multiple of $h/2$; $\gamma$ within 0.02 of 1 between them; (b) $\lvert D'_1 - c_x \rvert \le 0.06$ at every position, the fitted normal within 0.1° of 36°; (c) $\gamma \le 0.01$. The slopes of fact 2 are printed | (c) itself: a reader that returned the moment's motion as the line's would read $\gamma = 1$ there; $g_0 = 0.1$ fails (b) (fact 3) | no read of clause (ii), so no held chain |
| C7, one ring along its normal | rows 11 to 30 of § 7: M5.56 row 22 on H1 (U 19.497928, CONVERGED with K5 met on record) and row 24 on H2 (U 19.557304, the same), held by $D'_\nu$ at $a_j = D'_{\nu,\mathrm{free}} + (2 j - 1) h/2$, $j$ = 1, 2, 4, 6, from two start types (direct from the free end with noise, and the free end moved by $a_j - D'_{\nu,\mathrm{free}}$ along $\hat\nu$, with noise), and released from $j$ = 2 and 6 | clauses (i), (ii-a), (ii-b) and (iii) of § 2 at each spacing, each clause read on at least three targets with both starts. Printed: $\gamma_k$, DRIFT, U against the fixed-field U of the moved copy, the free center's offset from the nearest node plane along $\hat\nu$ | the clauses' failing inputs (§ 2) | the held ladder at that spacing, except by the rule FELL below |
| C8, the pair on its branch | rows 31 to 50: the reference of the spacing (§ 4) held by $D'$ at $t_k = D'_{\mathrm{ref}} - (4 k - 3) h$, $k$ = 1 to 4 (each ring moved by $(2k - 1.5) h$: 0.5, 2.5, 4.5 and 6.5 cells), by continuation (each from the end of the one before, the first from the reference) and by moved copies; releases from $k$ = 2 and 4 | clauses (i) to (iii) of § 2; and the step identity of M5.57's C6 on the continuation, counted between rungs in hold (the step from the reference printed): $\lvert \Delta U - T_k \rvert \le \max( r \lvert \Delta U \rvert, 10^{-4} )$ with $r$ = 0.05 at 0.5 and 0.10 at 0.375 (the bars of the ladder, M5.57 § 4), a step with $\lvert \Delta U \rvert \lt 2 \times 10^{-4}$ not counted, two counted steps needed | f taken with its sign reversed (the step identity); the clauses' failing inputs | the held ladder at that spacing |
| C9, two strengths | M5.57's C7: μ = 1 at targets 19.5, 15.5 and 11.5 of the inward ladder, from the start of the μ = 20 rung at the same target, read by the step identity between the two strengths, with the bars of C8 | as M5.57 § 2; **NOT READABLE** when fewer than two targets are read because $\lvert \Delta U \rvert \lt 2 \times 10^{-4}$ at them (a flat profile): it then withholds no word, and the band of the interior words and of the strict rule of OW57-2 at that spacing widens from $10^{-4}$ to $2 \times 10^{-4}$ | the hold energy counted into U | no word of § 5 at that spacing when read and not met |

**The order.** C0 runs first, then C1 to C6 in one process, before any relaxation of a plan row. C7 and C8 gate the ladder of their spacing; neither gates the other, and both run as soon as their inputs exist (C8 waits for the reference of its spacing). C9 runs beside the ladder it reads.

**The placement of the targets (fact 2).** The targets of C7 and C8 put each ring midway between node planes when the free center sits on one (row 30's rings sit 0.013 from a node plane); the ladder's targets do the same at 0.5 (§ 5). The trade: on a node plane the slope of $D'$ against the center is least (0.58 at width 1.4, 0.125 at width 1.0), so the hold's stiffness against an offset of the center, $\mu (\mathrm{d}D'/\mathrm{d}c)^2$, is 6 to 370 times smaller than midway, and an offset of 0.01 there costs the hold between $1.6 \times 10^{-5}$ (width 1.0) and $3.4 \times 10^{-4}$ (width 1.4) in energy, near the bar of the second step on U (about $2 \times 10^{-5}$ for one ring); midway the center is held most firmly and a rigid move still reads $\gamma = 1$. The risk kept: midway the moment moves fastest with the center, so a held state's $D'$ reads its target within the hold's tolerance while its center sits a little short of the rigid position; the gain reads that shortfall, and it is printed, not corrected. When a free center sits off a node plane (a turned branch, row 24), the targets are kept as written and the free center's offset is printed.

**FELL (fact 7).** A row of C7 whose ring ends with its normal more than 10° from the free end's, or a release of C7 more than $10^{-6}$ relative under the free end, reads FELL, with its U and normal printed. A fall is a property of the one-ring free state, not of the hold: the clauses of C7 are read on the rows that did not fall, and if fewer than three targets keep both starts, C7 at that spacing reads "no label (FELL)", which withholds the ladder of that spacing only when C7 at the other spacing has no word as well. The ladder at a spacing whose C7 reads FELL rests on C8 at that spacing and on C7 at the other.

**When clause (ii) fails.** At a spacing where C7 or C8 fails (ii-a) or (ii-b), the ladder of that spacing does not run, and its rows read "not run: the hold is not accepted (clause (ii) at C7 or C8)". There is no branch at another $g_0$: the value the author offered fails C1 and C6 on fixed fields (fact 3), and the plan stages no other value of its own (question 1 of § 10). A failure of (i), (iii) or the step identity likewise means no ladder at that spacing.

### 4. The lowest branch

**The starts, two per spacing besides the record's end, all on half-box 18.**

| Row | Spacing | Start | Noise |
| --- | --- | --- | --- |
| record | 0.5 | M5.56 row 30: coaxial, U 39.898680, CONVERGED with K5 met | |
| 1 | 0.5 | F375's end (M5.57 row 6, both rings turned 36°) interpolated to $73^3$ by `interp_to` (order 3), faces reset | yes |
| 2 | 0.5 | the start of row 1 at $x \gt 0$ and M5.56 row 30 at $x \le 0$ (one ring turned), faces reset | yes |
| record | 0.375 | F375: both rings turned 36°, U 39.963200, CONVERGED with K5 met | |
| 3 | 0.375 | M5.56 row 30 interpolated to $97^3$, faces reset: the start of F375 without its noise (coaxial) | no |
| 4 | 0.375 | F375 at $x \gt 0$ and the start of row 3 at $x \le 0$ (one ring turned), faces reset | yes |

Free descents, cap 30000, K5 on each end. **Start rule** (M5.57 § 3): no jump link anywhere, the box surface liftable with $\lvert q \rvert = 2$; a start that fails it reads "not run: the start rule". Row 3 has no noise so that a coaxial saddle can be found and tested: its K5 decides whether it is a minimum.

**The reference of a spacing.** Among the record's end and the ends of the rows of that spacing that are CONVERGED (a) to (d) with the second step met, K5 met, and TWO RINGS: the least U. Two ends are one state when U agrees within $10^{-6}$ relative, s within 0.05 and every normal within 2°. **Branch word:** COAXIAL when both $\theta_k \le 5°$, TURNED otherwise, the angles printed. The reference is called R50 at 0.5 and R375 at 0.375.

**When a lower end is found.** A row of § 4 whose end is CAPPED or STALLED, reads TWO RINGS, and lies more than $10^{-6}$ relative under the reference is resumed once from its last state against the same cap (logged as row $n + 200$), and the rule is applied again. If it still is not CONVERGED, the reference stands and the spacing is flagged **A LOWER END NOT CONVERGED**. The same flag is set by any end **of a pair row on the same grid** (a row of § 4, a release of C8 or of the ladder, a K5 of a pair row) that is CONVERGED with its second step met, K5 met, reads TWO RINGS, and lies more than $10^{-6}$ relative under the reference. A lower pair end that fails K5, or reads ONE OBJECT or neither, is printed and sets no flag; the one-ring rows of C7 never set it. A flagged spacing gives OW57-2 no word (§ 8).

**What the hold and the separation mean on a turned branch.** $D'$ holds the x-centroid of each half's weight; on a ring turned by $\theta$ the line spans $\pm R_L \sin\theta$ in x, so the in-plane mode that defeated M5.57's C5 is open in proportion to $\sin\theta$. C8 on the reference measures that directly, in the geometry of use. The abscissa is s, the full distance of the fitted centers, with $s_x$, $\theta_1$, $\theta_2$ and DRIFT printed per rung. A rung where either $\theta_k$ changes by more than 10° from the rung before is printed as "a turn on the ladder"; the step identity decides whether it is a jump.

**The merged references.** At 0.5, M5.56 row 33 (ONE OBJECT, CONVERGED with K5 met and its second step met on record). At 0.375, R375m (fact 8): row 5 relaxes it again with no noise, and its second step is met when row 5 ends CONVERGED within the bars of the second step of M5.57 § 1 (U within $10^{-6}$ relative, $D'$ within $10^{-4}$, $\mu_{\mathrm{free}} \le 0.003$, ONE OBJECT); row 6 is its K5. R375m is the merged reference at 0.375 when both are met. Otherwise $M_c$ and both readings of the merged end at 0.375 carry no label (M5.57 § 4 and § 15 item 12), the outward ladder at 0.375 still runs by § 5 and is printed, and OW57-2 has no word at 0.375.

### 5. The held ladders, the curve and the contact maximum

**Targets**, each ring midway between node planes at 0.5 (fact 2): inward 23.5, 21.5, 19.5, 17.5, 15.5, 14.5, 13.5, 12.5, 11.5, 9.5, 7.5, 5.5, 3.5, 1.5 from the reference (a target within 0.5 of $D'_{\mathrm{ref}}$ reads "not run: at the reference"); outward 9.5, 11.5, 13.5, 15.5, 19.5, 23.5 from the merged reference. The range of the level rule, strictly between $D'_{\mathrm{merged}}$ (8.44 at 0.5) and $D'_{\mathrm{ref}}$, holds 9.5 to 23.5. Each rung starts from the end of the one before; a rung that is not in hold does not stop its ladder, gives no point and flags the later rungs; two consecutive rungs not in hold break the ladder (M5.57 § 4), the rule read in target order once all rows of that ladder have ended, a rung "not run" counting as not in hold.

**At 0.5**, the inward ladder starts from R50 and the outward from M5.56 row 33.

**At 0.375, inward.** When the 0.5 inward ladder runs, R50 and R375 read the same branch word, and every normal of the two agrees within 10°, the 0.375 rungs are refinement starts from their 0.5 parents (M5.57 § 4: interpolated, faces reset, no noise, the parent's target and μ), run side by side as the parents end; a child whose parent is not in hold reads "not run: no parent". Otherwise the inward rungs at 23.5 to 11.5 start from moved copies of R375 (each half moved toward the mid-plane by $(D'_{\mathrm{ref}} - t) / 2$ along x, noise), side by side, and the rungs at 9.5 to 1.5 by continuation from the rung at 11.5. A moved copy is used only where the moved rings stay at least $R_L + 1.5$ from the mid-plane, which these targets meet ($s \ge 11$).

**At 0.375, outward (one rule).** The outward rungs are refinement starts from the 0.5 outward parents, as above. When the 0.5 outward ladder does not run, the 0.375 outward ladder starts from R375m by continuation, and runs only if R375m is the merged reference (§ 4); otherwise its rungs read "not run: no parent".

**Per rung**, the reads of M5.57 § 4 (U and its parts, the hold energy, f, $D'$, $D'_+ - D'_-$, $D$ with its regime, the pair word, s, radii, normals), and $s_x$, $\theta_k$, DRIFT. The classes **in hold**, **EVADED** (TWO RINGS and $\lvert D' - s \rvert \gt 0.5$; fact 2 bounds the lattice term near 0.19 for the pair at width 1.0) and **usable** are those of M5.57 § 4.

**The ladder's own acceptance (the author's clause (ii) on the ladder).** A read step is a step between neighboring usable TWO RINGS rungs of one ladder, the reference counting as the first rung of the inward ladder.

| Word | Rule |
| --- | --- |
| THE SEPARATION FOLLOWS THE TARGET | every read step of both ladders has $\gamma_k \ge 0.2$, with at least two read steps |
| NOT MONOTONE AT (targets) | some read step has $\gamma_k \lt 0.2$; the steps printed |
| TOO FEW STEPS | fewer than two read steps (a ladder that merges early, or loses rungs to EVADED); printed with the steps there are, and it withholds nothing: the hold was accepted by C7 and C8 |
| ONE STATE, TWO STATES | at targets 19.5, 14.5 and 11.5 of the inward ladder, the rung and its second start (rows 74 to 76 and 104 to 106: a moved copy of the reference where the rung was a continuation or a child, a continuation from the rung above where the rung was a moved copy) by clause (ii-b); at TWO STATES the lower U enters $E_{\mathrm{low}}$ and both are printed |
| NOT READ | at such a target, the rung or its second start not in hold; printed, and it withholds nothing |

**The curve, per spacing.** U against s for the usable TWO RINGS rungs of both ladders, the ONE OBJECT rungs at their $D'$, with $D'$, $\theta_k$ and the step-identity word of each step printed (M5.57 § 4: a failing step is a jump); BRANCHES as in M5.57 § 4; the closest approach reached: the least s among the usable TWO RINGS rungs, against $R_{L,1} + R_{L,2}$.

**The contact maximum, the merged end and their words** are those of M5.57 § 4, unchanged in definition: the level rule over the targets of the range, $E_{\mathrm{low}}(d)$, $E_{\min}$, the skip rule, INTERIOR MAXIMUM and NO INTERIOR MAXIMUM with the margin $10^{-4}$ (or $2 \times 10^{-4}$ when C9 is NOT READABLE), the K5 rule on the rung of the maximum, readings (i) and (ii) of the merged end (reading (ii) on the targets 9.5 and 7.5 next to $D'_{\mathrm{merged}}$ at 0.5), and the guard that the references be what they are called. The one change: $E_{\mathrm{ring}} = \tfrac12 U_{\mathrm{ref}}$, half the U of the reference of § 4 at that spacing. On an empty range no interior word is given and $M_c$ has no value (M5.57 § 15, item 13, the reading of record).

**Releases** (printed, no clause): the first inward rung that reads ONE OBJECT, and the first outward rung that reads TWO RINGS, each relaxed with no hold and printed with where it lands.

### 6. What a curve against the fitted separation bounds

A usable rung minimizes $E_\mu$ near the level $D' = d$; it is not a minimum at its fitted separation. With $E_s(\sigma)$ the least U over fields whose fit reads $s = \sigma$, every rung lies at or above $E_s$ at its own s, so U against s is a curve on or above $E_s$, and it may be multivalued where s is not monotone in the target. Three statements follow, and the findings use no other.

1. **The number scored does not depend on the abscissa.** $M_c$ is read on the levels of $D'$ (§ 5). $D'$ is continuous on fields, so every path from the free end to the merged end crosses every level of the range. If each usable rung were the least U on its level, $\max_d E_{\mathrm{low}}(d)$ would bound from below the highest point of every such path, the least barrier included. The ladders find local minima only: a lower state missed on a level lowers it. So $M_c$ is read as found, not as a bound (limit 5).
2. **No upper bound either.** A ladder whose every step passes the step identity, closed by a release that lands on the merged reference (a descent, on which U only falls), comes close to one continuous path from the free end to the merged end. The paths between neighboring rungs are not read, so its maximum is not shown to bound the least barrier from above.
3. **What the abscissa adds.** s places the maximum: the separation of the rung that holds $E^{\ast}$ is printed against $R_{L,1} + R_{L,2}$ as "where the maximum sits". The word "contact" of OW57-2 is not scored by any rule here (none says how close counts); its first clause is scored on the maximum before the merged end and $M_c \lt 0.1$, by M5.57 § 6.

**What a contact maximum, or its absence, says about OW57-2.** INTERIOR MAXIMUM with $M_c \lt 0.1$: a maximum before the merged end was found on the held levels, below 0.1 of the ring energy, read as found (a lower state on the level of the maximum would lower it, and could remove it). NO INTERIOR MAXIMUM: on every level of the range the least state found lies at or under the higher end. Since a merged end that is a local minimum of the action lies below the states next to it on its own branch (M5.57 § 6, fact (b)), such a reading means the held ladders found, on every level, a state under $U_{\mathrm{merged}}$ off that branch; a rise between the last level and the merged end, or between two neighboring targets, is not seen. **What it cannot say:** the height of the least barrier, its location on any coordinate but the levels, or whether the merged end and the free end are joined by a path that stays under the maximum found.

### 7. The rows, listed in full before the go

Seeds: the noise of row n is `default_rng(62400 + n)` and the noise of its K5 `default_rng(62700 + n)`. "Moved by $b$ along $\hat\nu$" means the field translated by $b$ along $\hat\nu$ by `map_coordinates` of order 3 on the six components, vacated layers by edge padding, faces reset. "Each half moved toward the mid-plane by $b$" means: a node of the + half takes the field at the point $b$ farther along $+\hat x$, a node of the − half the point $b$ farther along $-\hat x$ (the same interpolation and padding), the node plane $x = 0$ keeps its own value, faces reset.

| Rows | Grid | Start | Hold | Waits For |
| --- | --- | --- | --- | --- |
| 1 to 4 | P, P, P375, P375 | § 4 | none (cap 30000) | C0 to C6 |
| 5 | P375 | R375m, no noise (its second step) | none | C0 to C6 |
| 6 | P375 | R375m with noise (its K5) | none | C0 to C6 |
| 11 to 14 | H1 | M5.56 row 22, noise | $D'_\nu$ at $a_j$, $j$ = 1, 2, 4, 6 (0.25, 0.75, 1.75, 2.75 above the free value) | C0 to C6 |
| 15 to 18 | H1 | row 22 moved by $a_j - D'_{\nu,\mathrm{free}}$ along $\hat\nu$, noise | the same $a_j$, in order | C0 to C6 |
| 19, 20 | H1 | the ends of rows 12 and 14 | release | rows 12, 14 |
| 21 to 24 | H2 | M5.56 row 24, noise | $D'_\nu$ at $a_j$, $j$ = 1, 2, 4, 6 (0.1875, 0.5625, 1.3125, 2.0625 above the free value) | C0 to C6 |
| 25 to 28 | H2 | row 24 moved by $a_j - D'_{\nu,\mathrm{free}}$ along $\hat\nu$, noise | the same $a_j$, in order | C0 to C6 |
| 29, 30 | H2 | the ends of rows 22 and 24 | release | rows 22, 24 |
| 31 | P | R50, no noise | $t_1 = D'_{\mathrm{ref}} - 0.5$ | R50 |
| 32 to 34 | P | the end of the row before, no noise | $t_2, t_3, t_4$ ($D'_{\mathrm{ref}} - 2.5, -4.5, -6.5$) | the row before |
| 35 to 38 | P | R50, each half moved toward the mid-plane by $(2k - 1.5) h$, $k$ = 1 to 4, noise | $t_1$ to $t_4$ | R50 |
| 39, 40 | P | the ends of rows 32 and 34 | release | rows 32, 34 |
| 41 to 50 | P375 | as rows 31 to 40 with R375 ($t_k = D'_{\mathrm{ref}} - 0.375, -1.875, -3.375, -4.875$) | as rows 31 to 40 | R375 |
| 51 to 64 | P | the inward ladder, 51 from R50, each from the rung before | 23.5 to 1.5 of § 5 | C7 and C8 at 0.5 met (C7 by the rule FELL) |
| 65 to 70 | P | the outward ladder, 65 from M5.56 row 33 | 9.5 to 23.5 | the same |
| 71 to 73 | P | C9: the start of the μ = 20 rung at that target | 19.5, 15.5, 11.5 at μ = 1 | that start |
| 74 to 76 | P | the second start of § 5 at 19.5, 14.5, 11.5 (noise on a moved copy) | 19.5, 14.5, 11.5 | C7 and C8 at 0.5 met |
| 77, 78 | P | the first inward ONE OBJECT rung; the first outward TWO RINGS rung | release | those rungs |
| 81 to 108 | P375 | as rows 51 to 78, the starts by § 5 at 0.375 (children, or moved copies and continuation; outward children, or from R375m by § 5) | as rows 51 to 78 | C7 and C8 at 0.375 met (C7 by the rule FELL), and the parent when a child |
| K5 of n | the row's grid | the end of row n with noise $62700 + n$ | the row's hold | the end of row n |

**K5 is named on:** rows 1 to 4; the rung that holds $E^{\ast}$ and its two neighbors on the same ladder; the first inward ONE OBJECT rung of each spacing; every end that would be CONVERGED (d) with K5 met, a K5 relaxation excepted. Row 6 is itself the K5 of R375m. Every relaxation the text names has a row here; the summary lists every row with its end word, or "not run" with its rule.

### 8. The author's predictions and their scoring, frozen

The author registered nothing new for D1. The two predictions of M5.57, registered on 2026-11-25 03:28 UTC, quoted:

| # | Prediction | Confidence | Scored Here |
| --- | --- | --- | --- |
| OW57-1 | "in a larger box the free rings keep separating, so there is no minimum at finite d" | 60 percent | **not scored** |
| OW57-2 | "the held E(d) has a contact maximum below 0.1 of the ring energy, and the merged state is a local minimum" | 50 percent | by the strict rule of M5.57 § 6, with the additions below |

**OW57-1, why not.** D1 confirms the held rings, not the free pair on larger boxes. The ends a score would rest on (A1 to A5 of M5.57) are on record and their separations were read by the author in the post that asked for the score; a new run on half-boxes 24 and 30 would reproduce states whose separations are public, so no blind score is available, and the stub's rule that nothing of M5.57 is scored again stands. Printed beside, from M5.57 §§ 11 and 12, as the descriptor the author asked: the orientation angles 36° (F375, half-box 18 at 0.375), 43° (A2, half-box 24) and 50° (A5, half-box 30, CAPPED). Question 3 of § 10.

**OW57-2.** Per spacing, the strict tables of M5.57 § 6 unchanged ("a maximum before the merged end", "none", "unresolved"; "met", "not met", "no word"), on the quantities of § 5, with the band widened to $2 \times 10^{-4}$ where C9 is NOT READABLE. Added by this plan, each of which can only withhold a word: the spacing reads **no word** when (a) its ladder did not run (a control of § 3 not met); (b) its ladder reads NOT MONOTONE; (c) a target of § 5 reads TWO STATES; (d) the spacing is flagged A LOWER END NOT CONVERGED; (e) its merged reference is not met (§ 4); (f) a row its words need was cut (§ 12). TOO FEW STEPS and NOT READ withhold nothing. The two spacings combine as in M5.57 § 6 (met when both are met, not met when both carry words and neither is met, not scored otherwise). The score as written before the amendment of M5.57 is printed beside, with the same additions. Facts (a) to (f) of M5.57 § 6 are printed beside the score; fact (a) stands as written (reading (i) at 0.5 rests on the record's row 33).

### 9. Registered expectations

Expectations of the plan's drafter only; no script uses them; scored in the findings. None was tuned to a read of a stored field (none was made).

| # | Expectation | Confidence | Contradicted By |
| --- | --- | --- | --- |
| X1 | C7 at 0.5 meets (i) to (iii), with every $\gamma_k$ between 0.8 and 1.2 | 60 percent | a clause not met, or a gain outside |
| X2 | R50 reads TURNED | 50 percent | COAXIAL |
| X3 | R375 reads TURNED | 75 percent | COAXIAL |
| X4 | C8 is met at both spacings | 50 percent | either not met |
| X5 | no row of C7 at 0.375 reads FELL | 60 percent | a row that reads FELL |
| X6 | the inward ladder at 0.5 reads ONE OBJECT at some target of 1.5 or more | 55 percent | TWO RINGS or EVADED down to 1.5 |
| X7 | the contact maximum at 0.5 reads INTERIOR MAXIMUM | 40 percent | NO INTERIOR MAXIMUM |
| X8 | OW57-2 reads not scored | 55 percent | met or not met |

### 10. Open to the author before the go

Each question carries the default the run takes if the author does not answer.

| # | Question | Default |
| --- | --- | --- |
| 1 | At $g_0 = 0.1$ the moment fails two fixed-field controls (fact 3): on a ring turned 36° it reads up to 0.075 ($h = 0.5$) and 0.115 ($h = 0.375$) off the center's x, against a bound of 0.06 (0.047 and 0.0043 at 0.2); on a synthetic pair that reproduces three reads of row 30 it reads $D' - s = +0.107$, against 0.05 (+0.0095 at 0.2); along the normal it stays on a node plane over a quarter cell. If clause (ii) fails at 0.2, is there another remedy you want staged (another $g_0$, held to the same controls)? | none: the run holds at $g_0 = 0.2$, and a failure of (ii) at a spacing means no ladder there |
| 2 | "Reproducible": the same held state from two different starts at each target, or a gain that is the same at every step ("a reproducible 85 % response")? | the same state from two starts; the gains printed, not bounded |
| 3 | OW57-1 on the lowest converged end of each box rests on ends already read; D1 names the held rings. Leave OW57-1 out of this part? | out; the record's angles printed |
| 4 | A ladder with a step whose fitted separation moves less than 0.2 of the target's step, or that holds two states at one target, gives OW57-2 no word at that spacing (the acceptance rule applied to the ladder itself). Agreed? | yes |

### 11. Faults of the last plan, blindspot pass, consumers, research body

**The faults of M5.57's plan named at its review and in its § 15, and the rule each gets here.**

| Fault | Rule Here |
| --- | --- |
| The control pushed a ring in its plane while the ladder moves rings along their normals | C7 along the normal at both spacings; C8 on the pair on the branch of use (§ 3) |
| Ends ABNORMAL after restarts at gates near $10^{-6}$ had no word (A3, A5, M375, C5 at 1.0) | CONVERGED (d) with its K5, STALLED, and no K5 of a K5 (§ 1) |
| The restarts sentence ("with the gate not met") was not what the run did, and rule (c) as coded differed from its text (item 4) | the restarts and rule (c) are written as `m5_57_relax.py` applies them (§ 1) |
| The share clause of the regime had two readings (item 1) | one share over all inner nodes, the per-half shares printed (§ 1) |
| C6 would have counted steps only between rungs in hold (item 2) | C8 counts between rungs in hold, the step from the reference printed (§ 3) |
| The ladder-break rule at 0.375 was to be applied after the fact (item 6) | the break rule is read in target order once a ladder's rows have ended, a rung not run counting as not in hold (§ 5) |
| The row list and the seeds were written after the go (item 16) | § 7 lists every row, start, target and seed |
| A K5 the text named was left out of the queue (item 17) | every K5 is a row of § 7, run whatever its parent's word; the queue is that table |
| A smoke run on a field whose log was read before the control it informed (item 14) | the only test runs before the rows are C0's toy chains on synthetic fields on $33^3$ grids that no row uses; no stored end and no start of a row is relaxed outside its row |
| A control ran beside the control that gated it (item 15) | the Waits For column of § 7; the launcher starts no row before its gates have a verdict; C7 and C8 gate the ladder, not each other |
| A defect of the end classifier found at a control's first try (item 8) | both spellings recognized; C0 drives one toy chain to each end type, the first step after the go |
| The launcher stopped on its own "not run" records (item 10) | C0 runs the launcher on a mock queue first |
| The interior word on an empty range had two readings (item 13) | the reading of record, written in § 5 |
| A reference not CONVERGED with its second step met at 0.375 (item 12) | rows 5 and 6 settle R375m; the rule of § 4 when they do not |
| C5's bound asked the center to equal the target, which the author's rule replaces | the clauses of § 2, with the gain |

**Blindspot pass.**

| Family | Where It Lives Here | Guard |
| --- | --- | --- |
| Unvalidated instrument | the hold along the normal, the gain reader, the turned-branch hold, the end rules | C0, C6 (with a failing input), C7 and C8 in the geometry of use |
| Artifact read as result | the lattice term of $D'$ taken for a response; a rung set by μ or by its start; a gain read between sub-cell positions; a one-ring fall read as a failure of the hold | targets midway between node planes (fact 2); the abscissa is the fit; C9; two start types; the step identity; FELL |
| A check that cannot fail | a release from a state the hold barely moved; monotone with a gain floor of zero; a branch whose controls fail on fixed fields | releases from the far targets; the floor 0.2, failed by fact 4's input; no branch at $g_0 = 0.1$ (fact 3) |
| Resolution mistaken for accuracy | s to four decimals against a fit error of 0.0075; $M_c$ near the merged end's U | the bound 0.01; the margin $10^{-4}$ of M5.57, widened where C9 cannot read |
| A diagnostic outside its regime | $D'$ on a turned ring; synthetic rings standing for relaxed ones | fact 5 and C6 (b); limit 10 |
| The lowest branch taken as proven | the reference of § 4 | limit 6; the flag A LOWER END NOT CONVERGED, set by any lower converged pair end on the same grid |
| This plan's choices taken for the author's | the floor 0.2, the bound 0.01, DRIFT at 0.1, FELL, the starts, the targets and their placement, μ, no other $g_0$, the reading of "reproducible" | named as the plan's in the findings; § 10 |

**Consumers.**

| Sub-Result | Who Reads It | The Instrument Check It Needs |
| --- | --- | --- |
| C7 and C8, the hold accepted or not | the results post of M5.62 on discussion #186; the anti-recipe row of the hold in [`m5_theory_canonical.md`](../m5_theory_canonical.md) § 6 | C0 to C6, the end rules, K5 |
| The branch of each spacing and its angles | the same post | C5, K5 |
| The held curves, $M_c$, OW57-2 | the same post | C0 to C9, K5, the numbers check, the audit |
| The scorecard cells of M5 | only a later ruling of the repo owner | none from this plan |

**Research body.** This document (plan, findings, review). Scripts in [`../scripts/`](../scripts/), written by the builder after the go: `m5_62_d_hold.py` ($D'_\nu$, the moved copies, the hybrid starts, C6 under `--selftest`, and C1 to C5 by calling those of [`m5_57_hold.py`](../scripts/m5_57_hold.py)), `m5_62_d_relax.py` (C0, the rows of § 7, the end rules of § 1, K5, the launcher; `run` and `converged` of [`m5_57_relax.py`](../scripts/m5_57_relax.py) imported unchanged, with rule (d), the second step of a chain with no hold and the K5 queue added), `m5_62_d_reads.py` (the clauses, the words, the scores, the summary, the plots). They import [`m5_51_action.py`](../scripts/m5_51_action.py), [`m5_51_reads.py`](../scripts/m5_51_reads.py), [`m5_56_turn.py`](../scripts/m5_56_turn.py), `m5_57_hold.py` and `m5_57_relax.py` unchanged and write nothing into the folders of M5.56 or M5.57. Summary `m5_62_d_summary.json` in [`../data/`](../data/) (tracked); chain states in `../checkpoints/m5_62_d/` (local-only); plots `m5_62_d_*.png` in [`../plots/`](../plots/); nothing tracked over 1 MB.

### 12. Parallel shape, estimate, the cut, deviations, not computed

**Parallel shape.** One single-threaded process per row (the thread variables set to 1 before NumPy and numba load), in the shared pool of M5.62 (at most 12 single-threaded jobs at once across parts A, D, E and C). A descent is sequential and a ladder sequential by continuation, so the shape is chains side by side. Stage 0: C0 to C6, one process. Stage 1: rows 1 to 6 and the 20 rows of C7. Stage 2, per spacing as its reference is chosen: C8 (one chain of four, four moved copies, two releases). Stage 3, per spacing: the inward and outward chains, C9, the second starts, and at 0.375 the children as their parents end (or the moved copies side by side). Part D asks for 10 slots and can share down to 6: below that, side rows wait behind the chains. The queue's order is the priority: rows 1 to 6 and C7; C8; the ladders, C9, the second starts and the K5 of the rungs; the ladder releases. No GPU: the action needs double precision.

**Estimate, as run rules and classes.** 4 free rows (cap 30000), of the class of M5.56 row 30 (8184 iterations on $73^3$) and of F375 (16977 on $97^3$); rows 5 and 6, of the class of M375's K5 in M5.57 (504); 20 held and release rows on $49^3$ and $65^3$, of the class of M5.57's C5 rows (3404 and 3470 iterations); 20 held and release rows of C8 and 56 rows of the ladders, C9, second starts and releases on $73^3$ and $97^3$, of a class with no record (M5.57's row 12 was stopped unconverged at 3000), bounded by the cap of 10000 each; the K5 rows named. **The sequential path in iterations:** at 0.5, at most 30000 (a branch row) and 30000 (one resume), then 40000 (C8's chain), then 140000 (the 14 inward rungs), then 10000 (the K5 of a rung), all on $73^3$, followed by the last child at 0.375 (10000 on $97^3$); at 0.375 with its own inward chain, 60000 and 40000 on $97^3$, then the moved copies side by side (10000) and 50000 (the five continuation rungs at 9.5 to 1.5). Sub-agents: one builder, one numbers check on a different model, one adversarial audit in a fresh context with a neutral brief. The user's touchpoints: the go and the review; none between unless a control reaches its try cap. Autonomy: unattended from the go to the review.

**The cut.** Part D has no wall cap of its own: it is cut at the wall cap of the task, defined in [M5.62](m5_62_task_details.md). Row caps are in iterations (§ 1). At the cut, rows not started read "not run: the task's cap" and running rows are stopped and read CUT. Rows not started are cut in reverse priority: the ladder releases first, then the rows of stage 3 at 0.375, then those at 0.5. **At risk at a cut**, being last on the sequential path: the inward rungs at the low targets (9.5 to 1.5, the contact region) of the chain at 0.5 and their K5, the last children at 0.375, and, when 0.375 runs its own chain, its continuation rungs at 9.5 to 1.5. **Cut-safety:** a partial ladder gives the words its finished rows support by the rules of § 5 (the skip rule and the no-label rule of $M_c$, THE SEPARATION FOLLOWS THE TARGET or TOO FEW STEPS, ONE STATE needing both starts), and every word withheld by a cut names the row; OW57-2 then reads no word at that spacing by rule (f) of § 8.

**Deviations.** Anything forced off this plan takes the conservative option (the word withheld rather than given, the stricter reading) and is logged in the progress notes and in this document as it happens.

**Not computed.** OW57-1 and any free row on half-boxes 24 and 30 (§ 8); the orientation angle against the box size; the pinned half-lines (struck by D2); a hold at any $g_0$ other than 0.2 (fact 3); a hold on the fitted centers or on the degree moment; a lower merged state than the record's; a spacing below 0.375 or a box other than half-box 18; a turned class at a held separation (rung C of M5.57); the barrier as $h \to 0$; any dynamics; any exchange sign, spin or statistics; any cell of the scorecard.

**The plan audit and its fold (2026-11-29).** A fresh-context audit of the draft, with its own probes on synthetic fields and no descent, found no blocker, seven majors and nine minors; each was checked against this file, the code and the record (by a probe of the drafter's where it was a number) and all were folded. The majors: the branch at $g_0 = 0.1$ failed C1 and C6 on fixed fields (reproduced at plan time: 0.075 and 0.115 on the turned ring, +0.107 on the pair standing for row 30), so the branch and its 40 rows were removed, a failure of clause (ii) now means no ladder at that spacing, and question 1 gives the author the numbers; the one-ring reference on H2 is not the lowest state on record, so the rule FELL was added; the flag for a lower end now reads only pair ends on the same grid; the restarts and rule (c) are now written as the code applies them, with rule (d) named as new code checked by C0; a K5 is judged by (a) to (c) only, which stops its recursion; R375m's second step failed on its local record, so rows 5 and 6 settle it, with the rule when they do not; a short ladder has its own word, TOO FEW STEPS, which withholds nothing. The minors: one rule for the outward ladder at 0.375 and a fallback for children without parents; the targets moved midway between node planes, with the trade stated; fact 3's weights corrected for the sub-cell offset; the bars made consistent (the fit errors, the step identity at 0.375); fact 6 corrected (the second step's agreement in U, the radius and normal of the releases quoted from the summary, the end at 1.0 undecided without its K5); rules for an unread second start, a lower end that fails K5 or another word, and C9 on a flat profile; the toy chains and the mock queue made control C0, the first step after the go; the gating names the one post of M5.62 and the pool names part D, with the faults of M5.57 § 15 items 1, 2 and 6 given rules; the wall caps in hours removed, part D being cut at the task's wall cap, with the sequential path in iterations and the rung classes at risk. The fold was not audited again. The drafter and the auditor were instances of one model family in separate contexts.

**The author's answer to the four questions of § 10 (2026-11-29, appended; no rule above changes).** The questions reached the author in the post of 2026-11-29 14:00 UTC as questions 1 to 4 of ten. The author answered the same day at 18:34 UTC ([discussioncomment-20006631](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20006631); [thread record](m5_32_convo.md)): "Defaults for all ten, with three remarks". None of the three remarks is on this part, so each question of § 10 takes its default: no branch at $g_0 = 0.1$, and no ladder at a spacing where clause (ii) fails (1); the same held state from two starts, the gains printed (2); OW57-1 out of this part (3); no word for OW57-2 at a spacing whose ladder fails the acceptance rule (4). The answer is recorded in [M5.62](m5_62_task_details.md).

## FINDINGS: part D of M5.62 (2026-12-01)

> What the record holds. C0 to C6 were met (C6 at its second try, after a defect of the script's one-ring fit). The lowest branch is **COAXIAL** at spacing 0.5 (R50: both new starts relaxed to the record's state, M5.56 row 30) and **TURNED** at 0.375 (R375: F375 of M5.57, both normals 36.4° from the separation axis). **C7 at 0.5 is not met** (clause (ii-b) fails at the farthest target), **C7 at 0.375 reads no label (FELL)** (nine of its ten rows turned 49° to 55° and read FELL), **C8 is not met at 0.5** (at the farthest target both starts left the hold's geometry by turning, and the step identity fails on the two steps it counted, which were read between rungs within 0.04 of node planes, the placement plan § 3 states it avoids; § 15) **and at 0.375** (every row ended CAPPED). By the plan's rules no held ladder ran at either spacing, $M_c$ carries no value, and **OW57-2 is not scored**, strictly and as written. OW57-1 is not scored by this part (plan § 8).

All numbers below are read from [`m5_62_d_summary.json`](../data/m5_62_d_summary.json), written by `m5_62_d_reads.py --summary` from the chain records and the control records. The choices the plan names as its own (§ 11, the last row of the blindspot table: the floor 0.2, the bound 0.01, DRIFT at 0.1, FELL, the starts, the targets and their placement, μ, no other $g_0$, the reading of "reproducible") are the plan's, not the author's; so are the readings this part took where the plan was silent (§ 18).

### 13. The controls

| Control | Result | Tries | Deciding Numbers | The Failing Input, Run Once |
| --- | --- | --- | --- | --- |
| C0, the end rules and the queue | met | 1 | seven toy chains on a $33^3$ grid (a synthetic field: the vacuum $\mathrm{diag}(1, \delta, 0)$ turned about $\hat z$ at a uniform rate along x), each driven to one end type by a scripted stand-in for the optimizer (the real L-BFGS-B steps, then, where the type needs it, the optimizer's end message injected and small gradient steps taken through the callback), the end words being read by the unchanged code: the end by `gtol` (the optimizer's own end) read CONVERGED (a) at 463; the relative-reduction test in each of its two spellings read CONVERGED (c) after three restarts (at 463, 763, 1063); an abnormal end with steps after its restarts read CONVERGED (d), its K5 met (CONVERGED (a) at 116); an abnormal end whose restart took no step read STALLED with its K5 not met (stalled), and no K5 of that K5 was queued; an abnormal end far from rest (gate 0.318) read STALLED with no K5; the iteration cap (the optimizer's own run) read CAPPED. No end type of C0 came from the optimizer's own abnormal or relative-reduction end. On a mock queue the scheduler relaunched a job that ended without a record once, then wrote DIED; queued the dependent of a NOT RUN record, whose build read "not run: no source"; wrote the end file when every row had a record | a classifier that knows one spelling of the relative-reduction message: the chain of the older spelling read STALLED in place of CONVERGED (c) |
| C1, $D'$ known answers | met | 1 (repeated at 2) | M5.57's C1 unchanged: seeds $D'_\pm$ = 4.50011, 7.50004, 10.49996 at 0.5 and 4.50016, 7.50005, 10.49995 at 0.375; row 30: $D'$ = 25.5339 against $s$ = 25.5254; moved 2 cells along x: $+0.9999994$ and $-0.9999994$; 4 cells along y: $4.7 \times 10^{-9}$ | the weight not normalized: 516.65; $g_0 = 0.3$: share 0.9286 |
| C2, the gradient of $D'$ | met | 1 (repeated at 2) | worst central difference $3.8 \times 10^{-9}$ against the largest analytic entry $5.3 \times 10^{-2}$ | the normalization's derivative left out: 2.54 |
| C3, a smooth hold | met | 1 (repeated at 2) | every step within $8.3 \times 10^{-6}$ of the trapezoid; total change 0.4999997 | $D_+$ on the same path: off by 0.1189 |
| C4, the degree read | met | 1 (repeated at 2) | seeds $D$ = 9.081, 15.036, 21.007 at 0.5 and 9.049, 15.023, 21.006 at 0.375; rows 30 and 31: 25.482, in regime; row 33 out of regime at $d_c$ = 0, 2, 7.7, 12 | the lift radial about each center: $Q_-$ = −0.489, 4319 flips |
| C5, the two-ring reader | met | 1 (repeated at 2) | M5.56's C6 (TWO RINGS, $R_L$ 2.7459, circles 8.508 apart) and C17's pair part (two components of 132 nodes), unchanged | as there |
| C6, the response reader | met | 2 | (a) one ring of width 1.0 moved along its normal by $h/8$ over two cells: fitted center within 0.0037 ($h = 0.5$) and 0.0016 ($h = 0.375$), transverse under $1.1 \times 10^{-12}$, $D'_1$ within $1.8 \times 10^{-4}$ and $6.0 \times 10^{-5}$ of the center at the multiples of $h/2$, gains 0.9997 to 1.0005 between them; the pair moved apart from 20 to 21: fitted separation within 0.0075. (b) the ring turned 36° moved along x by $h/4$: $\lvert D'_1 - c_x \rvert \le 0.047$ ($h = 0.5$) and 0.0043 ($h = 0.375$), fitted normal 35.990° to 36.025°. (c) an isotropic node at (7, 0, 0), (8, 0, 0), (9, 0, 0): $D'_1$ 0.2434, 0.2782, 0.3129, the fitted center unmoved, gain 0.000. Printed, the slopes of fact 2: $\mathrm{d}D'_1 / \mathrm{d}c$ from 0.125 to 2.41 ($h = 0.5$) and from 0.50 to 1.58 ($h = 0.375$) | (b) at $g_0 = 0.1$: 0.0749 and 0.1147, over the bound 0.06 |
| C7, one ring along its normal | 0.5: **not met**; 0.375: **no label (FELL)** | 1 | § 15 | the failing inputs of the clauses, § 2 (C6 (c) for clause (ii)) |
| C8, the pair on its branch | 0.5: **not met**; 0.375: **not met** | 1 | § 15 | f with its sign reversed, on the counted steps at 0.5 (a read of the records): $T$ = −0.1535 and −0.3104, errors 0.268 and 0.534, failing; at 0.375 no step was counted |
| C9, two strengths | not run | 0 | it reads the ladders, which did not run | |

**C6 at try 1.** The script's one-ring fit was M5.51's line reader, whose first guess takes in every node with $g_{12} \lt 0.15$: the isotropic node of (c) at (8, 0, 0) and (9, 0, 0) pulled it off the ring and the fitted center jumped (gains −19.87 and −17.65; at (7, 0, 0) 0.000). Plan § 1 names the two-ring reader of M5.56 § 2 as the fitted coordinates, which fits each ring on its component of at least 4 nodes and so passes over an isolated node. The script's one-ring fit was changed to that reader's fit (a defect of the script; no threshold changed), in C6 and in the stop reads of the one-ring rows, before any row ran, and C1 to C6 ran again as try 2. C1 to C5 and C6 (a) and (b) read the same numbers at both tries.

### 14. The lowest branch (rows 1 to 6)

| Row | Spacing, Start | End | Iterations | U | $s$ | Normals From $\hat x$ | K5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| record | 0.5, M5.56 row 30 | CONVERGED | 8184 | 39.898680 | 25.5254 | 0°, 0° | met (on record) |
| 1 | 0.5, F375 interpolated to $73^3$ (turned 36°) | CONVERGED (a) | 7151 | 39.89868025121 | 25.5254 | 0.0014°, 0.0014° | met (CONVERGED (a) at 470) |
| 2 | 0.5, row 1's start at $x \gt 0$, row 30 at $x \le 0$ | CONVERGED (a) | 6759 | 39.89868025029 | 25.5254 | 0.0013°, 0.0013° | met (at 419) |
| record | 0.375, F375 (M5.57 row 6) | CONVERGED | 16977 | 39.963200 | 24.8068 | 36.41°, 36.41° | met (on record) |
| 3 | 0.375, row 30 interpolated to $97^3$ (coaxial), no noise | STALLED: abnormal after restarts at 17079 and 17120, gate $1.18 \times 10^{-5}$ | 17120 | 39.96319999 | 24.8068 | 36.41°, 36.41° | met (at 477) |
| 4 | 0.375, F375 at $x \gt 0$, row 3's start at $x \le 0$ | CONVERGED (a) | 12698 | 39.96319999 | 24.8068 | 36.41°, 36.41° | not met (stalled): abnormal after three restarts, at 572 |
| 5 | 0.375, R375m, no noise (its second step) | CONVERGED (a) at iteration 0, gate $8.6 \times 10^{-7}$ | 0 | 40.225388 | ONE OBJECT | | |
| 6 | 0.375, R375m with noise (its K5) | STALLED: abnormal at 433 after a restart that took no step, gate $8.0 \times 10^{-6}$ | 433 | 40.225388 | ONE OBJECT | | |

Every start of rows 1 to 4 passed the start rule (no jump link, the box surface liftable with $\lvert q \rvert = 2$).

**The references.** At 0.5 both new starts, the turned one included, ended on the record's coaxial state: the three ends are one state by § 4 (U within $3 \times 10^{-11}$ relative, $s$ within $1.4 \times 10^{-5}$, normals within 0.002°). R50 is the least of them, row 2; branch word **COAXIAL**. At 0.375 neither new end is eligible for the reference (row 3 is STALLED, row 4's K5 is not met), and neither lies under F375 by more than $10^{-6}$ relative, so no row was resumed and the flag A LOWER END NOT CONVERGED is not set at either spacing. Printed, deciding nothing: the coaxial start without noise (row 3) turned, and rows 3 and 4 read TWO RINGS within $2.5 \times 10^{-11}$ and $7.2 \times 10^{-11}$ relative of F375's U, $s$ within $3.2 \times 10^{-5}$ and $4.8 \times 10^{-5}$, normals 36.41°. R375 is F375 on record; branch word **TURNED**, both normals 36.41° from $\hat x$, $s$ = 24.8068.

**The merged reference at 0.375.** Row 5 ended at iteration 0 by `gtol` (R375m met the gradient tolerance without noise) and so within every bar of its second step against R375m. Row 6, the K5 of R375m, is judged by rules (a) to (c) only (§ 1): it ended by an abnormal line search after a restart that took no step, so it is not CONVERGED and R375m's K5 reads **not met (stalled)**. Printed, not a word: every other K5 clause was within its bar (U $6.7 \times 10^{-12}$ relative, $D'$ $2.5 \times 10^{-6}$, $\mu_{\mathrm{free}}$ $2.1 \times 10^{-5}$). By § 4, R375m is not the merged reference at 0.375.

![The branch search: U of each end against the larger angle of its ring normals from x, at both spacings](../plots/m5_62_d_branch.png)

![The gap g12 on the plane z = 0: the starts and ends of the branch search, R50 and R375, and held ends of C8 at both spacings](../plots/m5_62_d_fields_pair.png)

### 15. C7 and C8: the hold in the geometry of use

**C7 at 0.5** (H1, M5.56 row 22 held by $D'_\nu$ with $\hat\nu = \hat y$; the free $D'_\nu = -1.0 \times 10^{-6}$; the free center $1.5 \times 10^{-6}$ from a node plane along $\hat\nu$):

| $j$, Target $a_j$ | Direct Start (Rows 11 To 14) | Moved Copy (Rows 15 To 18) | Clause (ii-b) |
| --- | --- | --- | --- |
| 1, 0.25 | CONVERGED (a) at 1257, in hold; $c \cdot \hat\nu$ 0.24961 | CONVERGED (a) at 1155, in hold; 0.24961 | met |
| 2, 0.75 | (a) at 1395, in hold; 0.74883 | (a) at 1317, in hold; 0.74883 | met |
| 4, 1.75 | (a) at 2046, in hold; 1.74725 | (a) at 1498, in hold; 1.74725 | met |
| 6, 2.75 | (a) at 4235, in hold; 2.72854, normal 6.89° from the free end's, U 19.624690 | (a) at 1588, in hold; 2.74562, normal 0.00°, U 19.625315 | **not met**: 0.0171 apart (bound 0.01), U $3.19 \times 10^{-5}$ relative (bound $10^{-6}$), normals 6.89° apart (bound 2°) |

Clause (i) met (every held row CONVERGED (a), its second step met, its moment in regime, share 0.999999). Clause (ii-a) met: gains 0.9984, 0.9984, 0.9984, 0.9813 (direct) and 0.9984, 0.9984, 0.9984, 0.9984 (moved). Clause (iii) met: both releases (rows 19 and 20, from $j$ = 2 and 6) ended CONVERGED (a) on row 22 within $2.9 \times 10^{-11}$ and $9.8 \times 10^{-12}$ relative in U, the fitted center $1.23 \times 10^{-4}$ and $1.26 \times 10^{-4}$ from the free end's (bound 0.05). No row reads FELL (the largest change of a normal is 6.89°) and none reads DRIFT (largest 0.083). **C7 at 0.5: not met, on clause (ii-b) at $j = 6$.** Printed: the fixed-field cost of the moved copies above the free U, 0.0103, 0.0880, 0.5052, 1.5166 at $j$ = 1, 2, 4, 6; the held ends lie above it by 0.0010, 0.0094, 0.0512, and 0.1268 (row 14) and 0.1274 (row 18).

**C7 at 0.375** (H2, M5.56 row 24, $\hat\nu = \hat y$):

| Rows | End | The Ring's Normal From The Free End's | Reading |
| --- | --- | --- | --- |
| 21 to 24 (direct, $j$ = 1, 2, 4, 6) | CAPPED at 10000 | 52.5°, 53.1°, 51.6°, 54.8° | FELL |
| 25 (moved, $j = 1$) | CONVERGED (a) at 1432, in hold; $c \cdot \hat\nu$ 0.18719 ($D'_\nu$ 0.18720) | 0.0° | kept |
| 26 to 28 (moved, $j$ = 2, 4, 6) | CAPPED at 10000 | 53.6°, 49.3°, 54.9° | FELL |
| 29, 30 (releases from rows 22 and 24) | CONVERGED (a) at 4003 and 4750; U 19.5321980, 0.0251 under the free end | 52.1°, 51.7° | FELL |

No target keeps both starts, so **C7 at 0.375 reads no label (FELL)**: nine rows turned 49° to 55° and read FELL; the seven held ones ended CAPPED, with U from 19.5328 to 19.6004, above 19.532198; one row, the moved copy at the nearest target (row 25), kept its normal. Only the releases reached U 19.5321980, the value of the turned one-ring state of M5.56 § 23 (fact 7, 19.532198).

![C7: the fitted center along the normal against the target, both start types, at both spacings (crosses: rows that read FELL)](../plots/m5_62_d_c7.png)

![The gap g12 on the plane z = 0 of the one-ring states: the free rings, the two starts at j = 6 and a release at 0.5, and rows of C7 at 0.375](../plots/m5_62_d_fields_ring.png)

**C8 at 0.5** (R50 held by $D'$ at $t_k = D'_{\mathrm{ref}} - (4k - 3) h$, $D'_{\mathrm{ref}}$ = 25.5339):

| $k$, Target | Continuation (Rows 31 To 34) | Moved Copies (Rows 35 To 38) | Clause (ii-b) |
| --- | --- | --- | --- |
| 1, 25.034 | CONVERGED (a) at 3212, in hold; $s$ 25.0541, U 39.9038776 | (a) at 3243, in hold; 25.0541 | met |
| 2, 23.034 | (a) at 3810, in hold; 23.0649, U 40.0181473 | (a) at 3648, in hold; 23.0649 | met |
| 3, 21.034 | (c) at 3654, in hold; 21.0722, U 40.2418795 | (a) at 4091, in hold; 21.0722 | met |
| 4, 19.034 | CAPPED at 10000, not in hold; TWO RINGS, $D'$ 19.0361, $s$ 24.3823, both normals 35.2° from $\hat x$, U 40.281470 | CAPPED at 10000, not in hold; $D'$ 19.0364, $s$ 24.1343, normals 35.3° and 34.9°, U 40.279515 | not met ($s$ 0.248 apart) |

Clause (i) not met (rows 34 and 38). Clause (ii-a) not met: gains 0.9425, 0.9946, 0.9963, then −1.655 (continuation) and −1.531 (moved); the last two are read on rows 34 and 38, which are not in hold, and on the ends in hold alone the gains are 0.9425, 0.9946, 0.9963. Clause (iii) met: the releases from $k$ = 2 and 4 (rows 39 and 40) ended CONVERGED (a) on R50 within $2.6 \times 10^{-12}$ and $1.3 \times 10^{-11}$ relative in U and $7.4 \times 10^{-6}$ in $s$. The step identity on the continuation, $r$ = 0.05: from row 31 to row 32, $\Delta U$ = 0.1143 against $T$ = 0.1535 (error 0.0392, bound 0.0057); from 32 to 33, 0.2237 against 0.3104 (error 0.0866, bound 0.0112); the step 33 to 34 is not counted (row 34 not in hold); two counted steps, both failing. Printed, the step from the reference: $\Delta U$ = 0.0052 against $T$ = 0.0075. **C8 at 0.5: not met** (clauses (i), (ii-a), (ii-b) and the step identity). Printed, not a word: at $k = 4$ both ends read TWO RINGS with $D'$ on its target while the rings turned about 35° and moved off the axis, $s$ 24.1 to 24.4, the transverse drift of each center 7.1 to 7.5 (DRIFT), $\lvert D' - s \rvert \gt 0.5$.

**Where the rungs of C8 sat (the print § 3 owes).** R50's rings sit at $x = \pm 12.7627$: 0.237 from the nearest node plane and 0.013 from the midplane between two (the same as M5.56 row 30's, which R50 is one state with). The targets of § 3 move each ring by $(2k - 1.5) h$, half a cell and then whole cells, so the rings of the rungs in hold at 0.5 (rows 31 to 33 and 35 to 37) sit 0.027, 0.033 and 0.036 from node planes, the placement § 3 states it avoids (there the hold is least stiff). The targets were kept as written, by the plan's rule for a free center off a node plane. The two counted steps of the step identity were read between these rungs ($T / \Delta U$ = 1.343 and 1.387); the failure is read by the rule and no cause is assigned to it, since no row tested one. C8 at 0.5 is not met whatever the step identity reads: clause (i) fails at $k = 4$. At 0.375, F375's rings sit at $x = \pm 12.3941$, 0.019 from a node plane, so its targets put the rings midway as planned (rows 41 and 45 end 0.157 from a node plane).

**C8 at 0.375** (R375 held by $D'$, $D'_{\mathrm{ref}}$ = 24.8382, $t_k$ = 24.463, 22.963, 21.463, 19.963):

| $k$, Target | Continuation (Rows 41 To 44) | Moved Copies (Rows 45 To 48) | Clause (ii-b) |
| --- | --- | --- | --- |
| 1, 24.463 | CAPPED at 10000 (gate $1.1 \times 10^{-4}$); $s$ 24.4632, normals 39.3° | CAPPED (gate $4.0 \times 10^{-5}$); 24.4639, 39.3° | not met (neither in hold) |
| 2, 22.963 | CAPPED; 23.1253, 47.4° | CAPPED; 23.1173, 47.6° | not met |
| 3, 21.463 | CAPPED; 21.9250, 54.3° | CAPPED; 21.8487, 54.3° | not met |
| 4, 19.963 | CAPPED; 22.6169, 55.7°, drift 4.64 | CAPPED; 21.3119, 56.3°, drift 2.86 | not met |

Every held row ended CAPPED at 10000, so clause (i) is not met; clause (ii-a) is not met (gains 0.916, 0.892, 0.800, −0.461 by continuation; 0.914, 0.898, 0.846, 0.358 by moved copies, every one read on rows not in hold); (ii-b) not met (no row in hold); clause (iii) not met: both releases (rows 49 and 50) ended CAPPED at 10000, with U within $1.8 \times 10^{-9}$ and $1.6 \times 10^{-8}$ relative of R375 and $s$ within $1.1 \times 10^{-4}$ (printed). The step identity counted no step (no rung in hold). **C8 at 0.375: not met.** Printed, not a word: the rings turned further from $\hat x$ at each nearer target, 39° to 56°.

![C8: the fitted separation against the target, and U against the fitted separation, at both spacings (crosses: rows not in hold)](../plots/m5_62_d_c8.png)

### 16. The held ladders, C9, the curve and the contact maximum: not run

At 0.5 the ladder did not run by § 3: C7 at 0.5 is not met (clause (ii)), and C8 at 0.5 is not met. At 0.375 it did not run by the rule FELL: C7 at 0.375 reads no label (FELL), so the ladder rests on C8 at 0.375 and C7 at 0.5, and neither is met. Rows 51 to 78 and 81 to 108 read "not run: the hold is not accepted"; the records name C7 alone (at 0.5 "C7 at 0.5: not met", at 0.375 "C7 at 0.375: no label (FELL), C7 at 0.5: not met"), since the gates closed on C7's words before C8 had its word at either spacing; C8's words, not met at both, close the same gates. So no point of U against the fitted separation exists for either ladder at either spacing; the words THE SEPARATION FOLLOWS THE TARGET, NOT MONOTONE, TOO FEW STEPS, ONE STATE, TWO STATES, BRANCHES, the closest approach, $E_{\mathrm{low}}$, $E_{\min}$, $M_c$, INTERIOR MAXIMUM and NO INTERIOR MAXIMUM, and the two readings of the merged end carry no label at both spacings, and no K5 of a rung ran. C9 did not run.

### 17. The scores

| # | Prediction (registered 2026-11-25 03:28 UTC) | Score | Deciding Rule |
| --- | --- | --- | --- |
| OW57-1 | "in a larger box the free rings keep separating, so there is no minimum at finite d" | **not scored** | plan § 8 (out of this part); printed beside, the orientation angles on record: 36° (F375), 43° (A2), 50° (A5, CAPPED) |
| OW57-2, strict | "the held E(d) has a contact maximum below 0.1 of the ring energy, and the merged state is a local minimum" | **not scored** | 0.5: no word by addition (a) (its ladder did not run); 0.375: no word by additions (a) and (e) (its ladder did not run; the merged reference is not met) |
| OW57-2, as written before M5.57's amendment | the same | not scored | the same additions |

Printed beside: the interior reads unresolved at both spacings ($M_c$ without a value); no rung holds $E^{\ast}$; no target is skipped (none was read). Facts (a) to (f) of M5.57 § 6, which plan § 8 prints beside the score:

| Fact | Here |
| --- | --- |
| (a) reading (i) at 0.5 rests on the record's row 33, a scoring after the fact | not read: no ladder ran, so the merged end's readings carry no label |
| (b) on the merged end's own branch the levels next to $D'_{\mathrm{merged}}$ lie above $U_{\mathrm{merged}}$ | not read: no outward rung ran |
| (c) a profile under $U_{\mathrm{merged}}$ is scored not met by the strict score | not read: no level was read |
| (d) "met" and "not met by $M_c \ge 0.1$" are read as found | not read: no maximum and no $E_{\min}$ were read |
| (e) limit 9 beside OW57-2 when rung A reads KEEPS SEPARATING | not printed: OW57-1 is not scored by this part |
| (f) two spacings are a trend, not the limit $h \to 0$ | stands |

| # | Expectation | Confidence | Outcome |
| --- | --- | --- | --- |
| X1 | C7 at 0.5 meets (i) to (iii), every $\gamma_k$ between 0.8 and 1.2 | 60 percent | wrong: (ii-b) not met (the gains lie in the band) |
| X2 | R50 reads TURNED | 50 percent | wrong: COAXIAL |
| X3 | R375 reads TURNED | 75 percent | right |
| X4 | C8 is met at both spacings | 50 percent | wrong: not met at either |
| X5 | no row of C7 at 0.375 reads FELL | 60 percent | wrong: nine rows read FELL |
| X6 | the inward ladder at 0.5 reads ONE OBJECT at a target of 1.5 or more | 55 percent | not scored (not run) |
| X7 | the contact maximum at 0.5 reads INTERIOR MAXIMUM | 40 percent | not scored (not run) |
| X8 | OW57-2 reads not scored | 55 percent | right |

### 18. Deviations and readings

| # | Deviation Or Reading | Effect |
| --- | --- | --- |
| 1 | C6 not met at try 1 by a defect of the script's one-ring fit (§ 13); the fit was changed to the two-ring reader's, which § 1 names, and C1 to C6 ran again as try 2 before any row ran | none on a word; C1 to C5 read the same numbers twice |
| 2 | Row 6 (the K5 of R375m) was first read as a candidate for rule (d) and a K5 was run on it, which § 1 forbids (no (d) and no K5 for a K5). Found on reading its record, before any row used it; the classifier was corrected, row 6 reads STALLED, and its K5 record was set aside and is used by no read | R375m's K5 reads not met (stalled); R375m is not the merged reference at 0.375 |
| 3 | The readers that `run` of M5.57 calls at its stops (the route read, the major read, the tube of the second step) are replaced, as module attributes, by this part's readers (the moment $D'_\nu$ on the one-ring rows; the one-ring reads on $65^3$ as on $49^3$); `run` and `converged` are unchanged | none |
| 4 | Releases took the noise of § 1 (seed $62400 + n$): the noise row exempts only continuation rungs, refinement starts and the starts of rows 3 and 5 | none read |
| 5 | The second step of a chain with no hold (free rows, releases, the K5 of a free row) leaves out the $D'$ clause, as § 1 says; the K5 of a held row keeps it, and the K5 clauses keep it (M5.57 § 1) | none |
| 6 | The optimizer's evaluation cap (1.25 times the iteration cap) would read CAPPED; no row reached it | none |
| 7 | Row 5's second step was read against R375m (U, $D'$, $\mu_{\mathrm{free}}$, the pair word) with row 5 CONVERGED; row 6 was judged by M5.57's K5 clauses against R375m | as § 14 |
| 8 | The scheduler's gate of a ladder closes as soon as a control reads a word that withholds it, without waiting for the other control; the other control still ran to its end and is reported. Changed in the script during the run, after C7 at 0.5 read not met | none on a word |
| 9 | Rule (d) and the K5 of a resumed row ($n + 200$) were coded; no row was resumed and no row ended a candidate for (d) except row 6 (item 2) | none |
| 10 | No row was relaunched, none died, none was cut by the task's wall cap | |
| 11 | The scheduler's gate and the text of its NOT RUN records were taught the rule FELL (a ladder whose C7 reads no label (FELL) rests on C8 at its spacing and C7 at the other) during the run, after C7 at 0.375 had been read; the change wrote the NOT RUN records of rows 81 to 108 | no row was affected: the gate closed by the plan's rule |
| 12 | `classify` reads the iteration cap as CAPPED before it reads rule (b), where M5.57's end rule allows (b) at the cap; rule (b) is false on every CAPPED or STALLED end of this part (the smallest change in U between two major stops 5000 or more apart is $1.4 \times 10^{-6}$ relative, against $10^{-8}$) | none |
| 13 | The chain states live in `checkpoints/m5_62/d/`, where plan § 11 names `../checkpoints/m5_62_d/` | none (§ 21 gives the path) |
| 14 | A fault of the plan found in the record: § 3 says row 30's rings sit 0.013 from a node plane; the stored end puts them 0.013 from the midplane between two node planes (0.237 from the nearest). By § 3's rule for a free center off a node plane the targets were kept as written, and the rungs of C8 at 0.5 sat within 0.04 of node planes (§ 15) | none on a word: C8 at 0.5 fails clause (i) at $k = 4$ whatever the step identity reads |

### 19. What this does not show

The plan's limits, stated before the run, with what this run left of each. (1) Static states of one action, one descent per chain; no dynamics. (2) δ = 0.05 and half-box 18 only, closed boxes with faces held at the far field of $d_0 = 14$. (3) The hold, its moment and its strength are the plan's (M5.57 § 7), not states of the action. (4) Two spacings give a trend, not a limit $h \to 0$. (5) A held state is a minimum at a level of $D'$, not at a fitted separation; moot, no ladder ran. (6) The lowest branch is the lowest end found from the starts of § 4, not a proven global minimum. (7) The merged references are the record's ends; R375m was not accepted as the merged reference at 0.375 (row 6). (8) Nothing here reads an exchange sign, a spin or a statistics. (9) $E_{\min}$, $D'$ of the free end and the free end itself belong to the state that half-box 18's faces set. (10) The synthetic rings of C6 are not relaxed fields.

In this run the hold of § 1, held along the normal at $g_0 = 0.2$, moved one ring rigidly with gains 0.981 to 0.998 at 0.5, but at the farthest target the two starts ended in two states, and at 0.375 nine of ten rows turned 49° to 55° and read FELL (the held ones CAPPED), one row, the moved copy at the nearest target, keeping its normal; on the pair at 0.5 the hold moved both rings with gains near 1 over three rungs, at the fourth the rings turned and stayed apart while $D'$ met its target, and the step identity failed on the steps it counted; at 0.375 no held row of the pair converged within its cap. By the plan's rules no ladder ran, so nothing is read here about the energy against a held separation, a contact maximum, the merged end as a held minimum, or OW57-2. The lowest free state found is coaxial at 0.5 (three ends CONVERGED with K5 met, one state) and turned 36.4° at 0.375 (the record's end; two more ends printed, neither eligible).

**Not computed** (the plan's list, in full): OW57-1 and any free row on half-boxes 24 and 30; the orientation angle against the box size; the pinned half-lines (struck by D2); a hold at any $g_0$ other than 0.2; a hold on the fitted centers or on the degree moment; a lower merged state than the record's; a spacing below 0.375 or a box other than half-box 18; a turned class at a held separation (rung C of M5.57); the barrier as $h \to 0$; any dynamics; any exchange sign, spin or statistics; any cell of the scorecard.

### 20. The equation-to-code map (new code of this part)

| Term | Function | File |
| --- | --- | --- |
| $D'_\nu = \sum_{\mathrm{in}} (x \cdot \hat\nu) w / \sum_{\mathrm{in}} w$ and its gradient | `dprime_nu` | [`m5_62_d_hold.py`](../scripts/m5_62_d_hold.py) |
| $E_\mu = U + \tfrac{\mu}{2} (D'_\nu - a)^2$, $f = \mu (a - D'_\nu)$ | `Held.evaluate` (form `nu`) | `m5_62_d_hold.py` |
| moved by $b$ along $\hat\nu$; each half moved toward the mid-plane; the hybrid starts | `translate`, `halves_toward`, `hybrid` | `m5_62_d_hold.py` |
| the fitted circle of one ring (the two-ring reader's fit of its largest component) | `ring_fit` | `m5_62_d_hold.py` |
| C6 | `control_c6` | `m5_62_d_hold.py` |
| rules (a) to (c), the restarts, the second step, the stops | `run`, `converged` (unchanged) | [`m5_57_relax.py`](../scripts/m5_57_relax.py) |
| rule (d), STALLED, CAPPED, CUT, the second step with no hold, K5 | `classify`, `run_row`, `word`, `k5_state` | [`m5_62_d_relax.py`](../scripts/m5_62_d_relax.py) |
| the gain $\gamma_k$, clauses (i) to (iii), FELL, DRIFT, the step identity $T_k$ | `c7_verdict`, `c8_verdict`, `step_identity` | `m5_62_d_relax.py` |
| the reference of a spacing, the branch word, the lower-end rule | `ref_decision`, `branch_word` | `m5_62_d_relax.py` |
| the gates of the ladders; the queue | `ladder_gate`, `Sched.tick` | `m5_62_d_relax.py` |
| C0 | `control_c0` | `m5_62_d_relax.py` |
| the words of § 5, OW57-2 with the additions of § 8, the expectations, the plots | `ladder_reads`, `score_ow57_2`, `expectations`, `plots`, `fields` | [`m5_62_d_reads.py`](../scripts/m5_62_d_reads.py) |

### 21. The local arrays and how to regenerate them

The heavy arrays stay in `checkpoints/m5_62/d/` (gitignored). Every command runs from the research folder with `python3 -I` and the thread variables set to 1.

| Arrays | Script And Mode | Command |
| --- | --- | --- |
| `control_C0_try1.json`, `c0/try1/` (the toy chains) | `m5_62_d_relax.py`, C0 | `python3 -I scripts/m5_62_d_relax.py --c0 --try 1` |
| `control_C1_try2.json` to `control_C6_try2.json`, `controls_try2.json` | `m5_62_d_hold.py`, the fixed-field controls | `python3 -I scripts/m5_62_d_hold.py --selftest --try 2` |
| `chains/rNNN_<name>/` (stops `sNNNNN.npz`, `end.npz`, `state.json`, `log.txt`), `chains/rNNN_<name>.json` | `m5_62_d_relax.py`, one row | `python3 -I scripts/m5_62_d_relax.py --row N` (`--list` prints the rows; the references and the decided starts are read from `decisions.json`) |
| `chains/k5_rNNN_<name>/`, `.json` | `m5_62_d_relax.py`, K5 | `python3 -I scripts/m5_62_d_relax.py --k5 N` |
| the queue | `m5_62_d_relax.py`, the scheduler | `python3 -I scripts/m5_62_d_relax.py --tick`, repeated (one short process a step; it queues on the task's launcher) |
| `../data/m5_62_d_summary.json`, `../plots/m5_62_d_*.png` (tracked) | `m5_62_d_reads.py`, the summary | `python3 -I scripts/m5_62_d_reads.py --summary` |

**After the record: the author's answer of 2026-12-02.** Asked whether a held ladder is still wanted, the author answered "Third ladder: none" ([discussioncomment-20073321](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20073321); [thread record](m5_32_convo.md)): "a second instrument is not worth its controls now." The ladder is not run again and OW57-2 stays not scored; the note at the end of [M5.62](m5_62_task_details.md) holds the answer in full.
