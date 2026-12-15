# M12.1 method note: the longitudinal density-oscillation frequency, recomputed in clean rooms

> Task: [M12.1](../tasks/m12_1_task_details.md), the M12 column's certification gate. Record of the run: the [commitment](m12_1_commitment.md) (step 3, merged before the author's reference file was requested) and this note (step 5, after the file was revealed).
>
> **Verdict.** The author's reference value is reproduced: the solver room's $\widehat\omega$ differs from it by $4.6 \times 10^{-11}$, against the tolerance of $10^{-9}$ declared before the reveal, and the audit room's by $4.4 \times 10^{-11}$.
>
> **Scope**: one number, $\widehat\omega$ on one preparation (a 32 by 8 by 8 periodic lattice, $\kappa = \lambda = q = 1/2$, $h = 0.05$, 4,000 steps of the author's eleven-stage scheme, IEEE double precision); it licenses "the written equations and scheme, implemented by two parties who saw neither the author's code nor the value, return the author's value on this preparation" and does not license any physical reading of the system, any statement about the B, Y and Z stages or the second field component (which this preparation leaves idle), or any `MODELS.md` cell.

## 1. The equations

**The system** (the author's specification, restated in the [task document](../tasks/m12_1_task_details.md#the-system-the-authors-specification-restated)). A periodic lattice in units where $\hbar$ and the lattice spacing are 1. Each site $r$ carries $z_r \in \mathbb{C}^2$ with density $\rho_r = z_r^\dagger z_r$; each link from $r$ along axis $\mu$ carries two real fields $A_{r\mu}$ and $E_{r\mu}$ (temporal gauge); $U_{r\mu} = e^{iqA_{r\mu}}$.

```math
\begin{aligned}
F_{r\mu\nu} &= A_{r\mu} + A_{r+\mu,\nu} - A_{r+\nu,\mu} - A_{r\nu} \\
j_{r\mu} &= 2\kappa \ \mathrm{Im}\left( z_r^\dagger U_{r\mu}^{*} z_{r+\mu} \right) \\
i \dot z_r &= \kappa \sum_\mu \left( 2 z_r - U_{r\mu}^{*} z_{r+\mu} - U_{r-\mu,\mu} z_{r-\mu} \right) + \lambda \rho_r z_r \\
\dot A_{r\mu} &= -E_{r\mu} \\
\dot E_{r\mu} &= \sum_{\nu \ne \mu} \left( F_{r\mu\nu} - F_{r-\nu,\mu\nu} \right) - q j_{r\mu}
\end{aligned}
```

**The constraint**, with $\bar\rho$ the initial spatial mean of the density:

$$
G_r = \sum_\mu \left( E_{r\mu} - E_{r-\mu,\mu} \right) - q \left( \rho_r - \bar\rho \right) = 0
$$

**The preparation.** A 32 by 8 by 8 lattice, $\kappa = \lambda = q = 1/2$, $\epsilon = 10^{-4}$, $k = 2\pi/32$. For $r = (a, b, c)$ with indices starting at zero, $f_r = \cos(ka)$; $z_r(0) = (1 + \epsilon f_r, 0)$, $A(0) = 0$, the $y$ and $z$ components of $E$ at zero, and

$$
E_{r,x}(0) = q \left[ \epsilon \frac{\sin\left(k(a + 1/2)\right)}{\sin(k/2)} + \frac{\epsilon^2}{4} \frac{\sin\left(2k(a + 1/2)\right)}{\sin k} \right]
$$

so that $\bar\rho = 1 + \epsilon^2/2$ and $G_r(0) = 0$ up to rounding.

**The scheme.** One step of length $h = 0.05$ applies eleven exact subflows in the order P, B, X, Y, Z, S, Z, Y, X, B, P, each for $h/2$ except S for $h$. P advances $A$ by $-E$ times the stage length; B adds the plaquette force to $E$; an axis stage X, Y or Z is the exact flow of that axis's whole hopping operator at fixed $A$, all bonds at once, with the exact time integral of $-q j$ added to that axis of $E$ (reading (a), confirmed by the author, [Amendment 1](../tasks/m12_1_task_details.md#amendment-1-2026-12-14-before-any-packet-was-built-the-authors-answers)); S multiplies $z_r$ by $e^{-ih\lambda\rho_r}$. The constraint and the norm are read on the raw evolution, with no projection and no norm reset.

**The observable.** The saved series and the reported number, for $n = 0, \ldots, 4000$:

$$
d_n = \frac{\sum_r f_r \left( \rho_r(nh) - \bar\rho \right)}{\sum_r f_r^2}
\qquad
\widehat\omega = \frac{1}{h} \arccos \left( \frac{\sum_{n=1}^{3999} d_n \left( d_{n+1} + d_{n-1} \right)}{2 \sum_{n=1}^{3999} d_n^2} \right)
$$

**The comparison (G6).** With $\omega_{\mathrm{ref}}$ the value in the author's file, opened only after its SHA-256 matched the replacement commitment:

$$
\mathrm{agree} \iff \lvert \widehat\omega_{\mathrm{solver}} - \omega_{\mathrm{ref}} \rvert \le 10^{-9}
$$

## 2. Equation-to-code map

Two rooms implemented the scheme by different routes for the axis stage; G6 reads the solver room's `results.json`, and the audit room's script is independent of the solver's. Links into the returns are pinned to the commitment's merge commit `6da04e3b`.

| Term | Solver room | Audit room |
| --- | --- | --- |
| The neighbors $r + \mu$ and $r - \mu$ on the periodic lattice | `fwd`, `bwd`: [`solve.py` L31-L36](https://github.com/openwave-labs/openwave/blob/6da04e3b2bdb8332fc094437d4a7eb0bf8244d2d/openwave/xperiments/m12_torphy/research/m12_1/returns/solver/solve.py#L31-L36) | `fwd`, `bwd`: [`solve.py` L23-L28](https://github.com/openwave-labs/openwave/blob/6da04e3b2bdb8332fc094437d4a7eb0bf8244d2d/openwave/xperiments/m12_torphy/research/m12_1/returns/audit/solve.py#L23-L28) |
| $\rho_r$ and the constraint $G_r$ | `rho_of`, `gauss`: [`solve.py` L40-L46](https://github.com/openwave-labs/openwave/blob/6da04e3b2bdb8332fc094437d4a7eb0bf8244d2d/openwave/xperiments/m12_torphy/research/m12_1/returns/solver/solve.py#L40-L46) | `rho_of`, `constraint`: [`solve.py` L31-L37](https://github.com/openwave-labs/openwave/blob/6da04e3b2bdb8332fc094437d4a7eb0bf8244d2d/openwave/xperiments/m12_torphy/research/m12_1/returns/audit/solve.py#L31-L37) |
| $\int_0^\tau j_{r\mu} \ dt$, added to $E$ as $-q$ times it | inside `axis_stage`: [`solve.py` L108-L119](https://github.com/openwave-labs/openwave/blob/6da04e3b2bdb8332fc094437d4a7eb0bf8244d2d/openwave/xperiments/m12_torphy/research/m12_1/returns/solver/solve.py#L108-L119) (a function `current` at L49-L52 states $j$ but is never called) | inside `stage_axis`: [`solve.py` L84-L96](https://github.com/openwave-labs/openwave/blob/6da04e3b2bdb8332fc094437d4a7eb0bf8244d2d/openwave/xperiments/m12_torphy/research/m12_1/returns/audit/solve.py#L84-L96) |
| Stage P, $\dot A = -E$ | `stage_P`: [`solve.py` L56-L57](https://github.com/openwave-labs/openwave/blob/6da04e3b2bdb8332fc094437d4a7eb0bf8244d2d/openwave/xperiments/m12_torphy/research/m12_1/returns/solver/solve.py#L56-L57) | `stage_P`: [`solve.py` L41-L42](https://github.com/openwave-labs/openwave/blob/6da04e3b2bdb8332fc094437d4a7eb0bf8244d2d/openwave/xperiments/m12_torphy/research/m12_1/returns/audit/solve.py#L41-L42) |
| $F_{r\mu\nu}$ and stage B | `plaquette`, `stage_B`: [`solve.py` L60-L71](https://github.com/openwave-labs/openwave/blob/6da04e3b2bdb8332fc094437d4a7eb0bf8244d2d/openwave/xperiments/m12_torphy/research/m12_1/returns/solver/solve.py#L60-L71) | `F`, `stage_B`: [`solve.py` L45-L59](https://github.com/openwave-labs/openwave/blob/6da04e3b2bdb8332fc094437d4a7eb0bf8244d2d/openwave/xperiments/m12_torphy/research/m12_1/returns/audit/solve.py#L45-L59) |
| Stage S, $e^{-ih\lambda\rho_r}$ | `stage_S`: [`solve.py` L74-L75](https://github.com/openwave-labs/openwave/blob/6da04e3b2bdb8332fc094437d4a7eb0bf8244d2d/openwave/xperiments/m12_torphy/research/m12_1/returns/solver/solve.py#L74-L75) | `stage_S`: [`solve.py` L62-L63](https://github.com/openwave-labs/openwave/blob/6da04e3b2bdb8332fc094437d4a7eb0bf8244d2d/openwave/xperiments/m12_torphy/research/m12_1/returns/audit/solve.py#L62-L63) |
| An axis stage: the exact hopping flow and $\int_0^\tau j \ dt$ added to $E$ | `line_hamiltonians`, `axis_stage`: each line's Hermitian hopping matrix, diagonalized: [`solve.py` L78-L120](https://github.com/openwave-labs/openwave/blob/6da04e3b2bdb8332fc094437d4a7eb0bf8244d2d/openwave/xperiments/m12_torphy/research/m12_1/returns/solver/solve.py#L78-L120) | `stage_axis`: a gauge change spreading each line's link phase evenly, then a Fourier transform: [`solve.py` L66-L101](https://github.com/openwave-labs/openwave/blob/6da04e3b2bdb8332fc094437d4a7eb0bf8244d2d/openwave/xperiments/m12_torphy/research/m12_1/returns/audit/solve.py#L66-L101) |
| The step, P B X Y Z S Z Y X B P | `step`: [`solve.py` L123-L134](https://github.com/openwave-labs/openwave/blob/6da04e3b2bdb8332fc094437d4a7eb0bf8244d2d/openwave/xperiments/m12_torphy/research/m12_1/returns/solver/solve.py#L123-L134) | `step`: [`solve.py` L104-L117](https://github.com/openwave-labs/openwave/blob/6da04e3b2bdb8332fc094437d4a7eb0bf8244d2d/openwave/xperiments/m12_torphy/research/m12_1/returns/audit/solve.py#L104-L117) |
| The preparation | `prepare`: [`solve.py` L186-L197](https://github.com/openwave-labs/openwave/blob/6da04e3b2bdb8332fc094437d4a7eb0bf8244d2d/openwave/xperiments/m12_torphy/research/m12_1/returns/solver/solve.py#L186-L197) | `initial`: [`solve.py` L189-L200](https://github.com/openwave-labs/openwave/blob/6da04e3b2bdb8332fc094437d4a7eb0bf8244d2d/openwave/xperiments/m12_torphy/research/m12_1/returns/audit/solve.py#L189-L200) |
| $d_n$, $\widehat\omega$, the constraint and norm readings | `run`: [`solve.py` L200-L219](https://github.com/openwave-labs/openwave/blob/6da04e3b2bdb8332fc094437d4a7eb0bf8244d2d/openwave/xperiments/m12_torphy/research/m12_1/returns/solver/solve.py#L200-L219) | `run`: [`solve.py` L203-L223](https://github.com/openwave-labs/openwave/blob/6da04e3b2bdb8332fc094437d4a7eb0bf8244d2d/openwave/xperiments/m12_torphy/research/m12_1/returns/audit/solve.py#L203-L223) |
| G1 to G5 and the recompute of $\widehat\omega$ from each series | [`m12_1_compare_rooms.py`](https://github.com/openwave-labs/openwave/blob/main/openwave/xperiments/m12_torphy/research/scripts/m12_1_compare_rooms.py), frozen before the rooms opened | |
| G6: the hash check and the transcription | `parse_reference`, `open_reference`: [`m12_1_g6_compare.py` L59-L78](https://github.com/openwave-labs/openwave/blob/main/openwave/xperiments/m12_torphy/research/scripts/m12_1_g6_compare.py#L59-L78) | |
| G6: the rooms' values, pinned to the commitment's hashes and declared value | `read_rooms`: [`m12_1_g6_compare.py` L81-L89](https://github.com/openwave-labs/openwave/blob/main/openwave/xperiments/m12_torphy/research/scripts/m12_1_g6_compare.py#L81-L89) | |
| G6: the comparison at $10^{-9}$ and the edge note | `compare`: [`m12_1_g6_compare.py` L105-L109](https://github.com/openwave-labs/openwave/blob/main/openwave/xperiments/m12_torphy/research/scripts/m12_1_g6_compare.py#L105-L109) | |
| G6: the mutations | `main`: [`m12_1_g6_compare.py` L160-L180](https://github.com/openwave-labs/openwave/blob/main/openwave/xperiments/m12_torphy/research/scripts/m12_1_g6_compare.py#L160-L180) | |

## 3. Results, each beside its gate

The gates were frozen in the [task document](../tasks/m12_1_task_details.md#proposed-checks-frozen-at-plan-before-the-run) before the packet was built. G1 to G5 are recorded in full in the [commitment](m12_1_commitment.md#2-the-checks-as-frozen); G6 is new here.

| Check | Gate | Outcome |
| --- | --- | --- |
| G1 | the two rooms' $\widehat\omega$, by different routes for the axis stage, within $10^{-9}$ | ✅ difference $1.454 \times 10^{-12}$ |
| G2 | largest constraint residual over all sites and steps below $10^{-10}$ | ✅ $1.67 \times 10^{-11}$ (solver) and $2.95 \times 10^{-14}$ (audit) |
| G3 | largest relative change of the total norm below $10^{-10}$ | ✅ $8.55 \times 10^{-12}$ and $1.18 \times 10^{-14}$ |
| G4 | a broken stepper (the current integral left out of the first X stage) is rejected | ✅ rejected in both rooms: constraint residual $1.9 \times 10^{-4}$ |
| G5 | $\widehat\omega$ within a relative $5 \times 10^{-3}$ of the continuous-time linear frequency | ✅ both rooms a relative $2.24 \times 10^{-5}$ above it |
| G6 | the solver room's $\widehat\omega$ against the author's revealed value at $10^{-9}$ absolute, both numbers shown | ✅ agree: difference $4.585 \times 10^{-11}$, not at the edge; eight mutations caught (table below) |

**The G6 numbers** ([`m12_1_g6_compare.json`](../data/m12_1_g6_compare.json)):

| Quantity | Value |
| --- | --- |
| The author's value, as written in the file | 0.5192263651 |
| The solver room's $\widehat\omega$ (the one G6 reads), equal to the value declared in § 8 of the commitment; its `results.json` matches the hash in § 7 | 0.51922636505414810 |
| The audit room's $\widehat\omega$ (beside it) | 0.519226365055602157 |
| Solver minus author | $-4.585 \times 10^{-11}$ |
| Audit minus author | $-4.440 \times 10^{-11}$ |

**A reading made after the reveal, not declared before it.** The author's value is written to ten significant digits, so half a unit in its last place is $5 \times 10^{-11}$, and both rooms' values lie within it: by $4.1 \times 10^{-12}$ (solver) and $5.6 \times 10^{-12}$ (audit), about three and four times the distance G1 measured between the rooms. The comparison therefore resolves agreement to the precision the file carries and no further. This reading decides nothing; the verdict is the declared one above.

**Opening the file.** The author attached `L47-reference-v2.txt` to a [reply on discussion #790](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20426195) on 2026-12-15. Its bytes, as downloaded, are kept unchanged at [`../m12_1/reference/L47-reference-v2.txt`](../m12_1/reference/L47-reference-v2.txt).

| Check | Result |
| --- | --- |
| SHA-256 of the bytes as received | `2343f8c43d424ae492268f4bb40ff44fcb639c3667f51a8771eb27295ff81768`, equal to the replacement commitment posted on 2026-12-13 ([Amendment 1](../tasks/m12_1_task_details.md#amendment-1-2026-12-14-before-any-packet-was-built-the-authors-answers)) |
| Format | 144 bytes, printable ASCII, no byte-order mark, line feeds only, a final line feed: as the author stated |
| Content | a header line `Torus Physics \| proposed M12.1 \| L47 \| h=0.05 \| n=4000`, then `omega=0.5192263651`, then `salt=` and 64 hexadecimal characters. The step and the step count in the header match the plan; `L47` is the file's own label, which the plan does not define |
| Screen | `check_pr_safety.py --paths` on the file: no finding. Nothing in it was executed; it was read as bytes |
| The maintainers' transcription | `0.5192263651`, typed by hand from a hex dump of the file and checked by the script against the value parsed from it |

| Mutation | Caught |
| --- | --- |
| The author's value moved by $+2 \times 10^{-9}$, then by $-2 \times 10^{-9}$ | ✅ both turn the comparison to disagree |
| The solver room's value moved by $+2 \times 10^{-9}$, then by $-2 \times 10^{-9}$ | ✅ both turn the comparison to disagree |
| One byte of the file's value changed | ✅ the hash refuses the file |
| A transcription off in the last digit | ✅ the transcription check refuses it |
| Each room's `results.json` with its value altered | ✅ the pin to the commitment's hash refuses it, for the solver room and for the audit room |

**What the commitment binds.** The replacement hash was posted before any packet or room output existed, so it binds this comparison as the original would have. What the record cannot show is that the replacement file holds the same value as the original, whose salt the author lost (Amendment 1); the original commitment, `c20295bb…0ef62`, stays recorded with its opening unavailable.

## 4. What was not computed

| Not done | Why it matters |
| --- | --- |
| The B, Y and Z stages and the second field component under load | The preparation keeps every plaquette at zero, is uniform along $y$ and $z$ and leaves the second component at zero, so those stages act as the identity. Agreement here says nothing about them |
| The author's own code | It is not public. The agreement shows that the author's implementation and the written specification coincide on this preparation, to ten digits |
| The author's round-off guards | The author's code carries guards for line closure and total norm; the rooms ran the raw evolution. The author's value is rounded, so the solver room may sit up to about $9.6 \times 10^{-11}$ from the author's unrounded number. Any effect of the guards larger than that is excluded, and it is inside the tolerance: the guards are not in question at the G6 tolerance. Below it, the file cannot tell |
| Any comparison with the author beyond $\widehat\omega$ | Only the one number was compared. The series $d_n$ and the constraint and norm residuals were not compared with the author's, which were not revealed |
| Any other preparation, size, step or run length | One preparation, one step size, 4,000 steps. The rooms' drift readings (the [commitment](m12_1_commitment.md#2-the-checks-as-frozen), § 2) are for this run only |
| An implementation by a different model family | Both rooms are sessions of one model family, so an error common to both, in a part they transcribed the same way from the packet, would not be caught by G1. G6 is the check on that: the author's value comes from code neither room saw |
| Any physical reading | The number is a frequency of the scheme on one preparation. No claim about particles, fields or units follows from it |
| A `MODELS.md` cell | None moves. The certification gate admits the column's rows to be tested; it awards no cell |

**The claim this run earns.** A context-isolated, independent-method reproduction in the terms of [`CLEAN_ROOM_STANDARDS.md`](../../../../../dev_docs/CLEAN_ROOM_STANDARDS.md) § 1. The rooms were never handed a target, the transcripts show it, and both stated that they recalled no value of $\widehat\omega$; both recognized the general type of system, and both derived the continuous-time linear frequency in the session (deviation 1 of the commitment).

## 5. Deviations

The seven deviations of the rooms are logged in the [commitment](m12_1_commitment.md#4-deviations-and-disclosures-logged-as-they-happened), § 4. None touches the ordering: G1 to G5 and both rooms' values were merged on main (`6da04e3b`) before the author's file was requested.

One more, from the record of the run rather than the rooms:

| # | What happened | What was done |
| --- | --- | --- |
| 8 | [`CLEAN_ROOM_STANDARDS.md`](../../../../../dev_docs/CLEAN_ROOM_STANDARDS.md) § 10 deletes a room only after the run's write-up is done. Amendment 2 declared the teardown "after the commitment merges" and also declared no deviation from § 14; the two rooms were deleted on 2026-12-14, after the commitment merged and before this note | Disclosed here. No detail of this note needed the rooms: every number is read from the committed returns, whose hashes are in § 7 of the commitment, and the transcripts are kept. They are in the run's checkpoint folder in the maintainers' local checkout, outside the tracked tree and kept after close, and that disk is covered by the maintainers' local backups |

## 6. Minimal inspection set

| # | Artifact | What it is |
| --- | --- | --- |
| 1 | [`returns/solver/solve.py`](../m12_1/returns/solver/solve.py) | The solver room's implementation: the stages, the step, the preparation and $\widehat\omega$ (§ 2 maps every term) |
| 2 | [`returns/audit/solve.py`](../m12_1/returns/audit/solve.py) | The audit room's independent implementation, by the other route for the axis stage |
| 3 | [`m12_1_g6_compare.py`](../scripts/m12_1_g6_compare.py) | G6: the hash, the transcription, the pins, the comparison, the mutations |
| 4 | [`m12_1_compare_rooms.py`](../scripts/m12_1_compare_rooms.py) | G1 to G5, frozen before the rooms opened |

The rooms' scripts are returns, kept byte for byte as the commitment hashed them, so they are not reshaped into a small module whose docstring carries these equations (requirement 3 of the standard): § 1 above is the equations, and § 2 maps them into both scripts. The receipt of the run, the record of what ran, is [`m12_1_receipt.json`](../data/m12_1_receipt.json). It was written at close from the record, not by the launcher at run time: the rooms' times are those of the commitment, the reruns' wall times are from their logs, and the audit room rerun's clock times are known to the minute only. Its job logs are not kept in the repository.

## 7. Audit record

An independent second agent, briefed to refute, audited this note, the G6 script and its output, the receipt and the task document's close-out, in two passes on 2026-12-15. It recomputed the file's hash, its value and both differences from the raw bytes with its own script, reran the G6 script on a copy (output byte-identical), altered a room's `results.json` to test the pins, walked every line range of § 2 in both rooms' scripts, checked the equations against the task document symbol by symbol, and checked every link and anchor. No verdict changed, and no claim was refuted.

| What the audit found | What was done |
| --- | --- |
| The script read the solver's value without checking it against the commitment: an altered `results.json` was compared without a warning | Both rooms' `results.json` are now pinned to their hashes in § 7 of the commitment and the solver's value to § 8; a mutation on each file shows the pin refuses it, and a refusal rewrites the output file |
| The map's row for the current pointed at a function the solver's script never calls | The row now points at the block inside the axis stage that integrates the current and names the unused function |
| No validation receipt and no inspection set; requirement 3 not met by the returned scripts | The receipt is written and its making disclosed; § 6 added, with the reason requirement 3 is not met |
| The rooms were deleted before this write-up, against § 10 of the clean-room standard, and the record did not say so | Deviation 8 in § 5 |
| The rounding of the author's value was read after the reveal but presented as part of the verdict; the round-off guards were called "not in question" without a bound | The reading is labeled as made after the reveal and deciding nothing; the guards are bounded at the G6 tolerance |
| Smaller points: indices from zero, a line range, function names, the shift helpers, the margins' ratio, one wording | Fixed |
| Links to the G6 script on the main branch do not resolve until this change merges | Left as they are: the method-note standard allows main-branch links for a task's own files |
