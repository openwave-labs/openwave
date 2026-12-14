# M12.1: THE CERTIFICATION GATE, blind recompute of a longitudinal density-oscillation frequency

> Roadmap row: [`../m12_roadmap.md`](../m12_roadmap.md) M12.1 (maintainer-run). Status: 🚧 **STAGED 2026-12-13**, not run. Task source: the author's offer and written specification in the application thread, [discussion #790, the comment of 2026-12-13](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20352365). SHA-256 of that comment's `body` field exactly as the GitHub GraphQL API returned it on 2026-12-13 (UTF-8, 3,925 bytes, CRLF line endings kept, nothing canonicalized): `7447f60142dbadc8999bbd3e711a1096226e0f02247310d6948be6d78714ba76`.

## TASK PLANNING (2026-12-13, registered at staging; the checks are frozen at PLAN, before the run)

### Scope

An independent recompute of one number on the M12 column's pinned system: the angular frequency of a small longitudinal density oscillation, as the author's stepping scheme returns it. It is the column's certification gate ([`ONBOARDING_MODELS.md`](../../../../../ONBOARDING_MODELS.md) § 3.2 step 5): not a new result, a check that one existing number holds up, by someone who has not seen it.

What it certifies: that the equations and the scheme, as written, can be implemented by someone who has seen neither the author's code nor the value, and return the author's number. The author's implementation is not public, so agreement also shows that it and the written specification coincide on this preparation.

What it does not certify: the preparation is uniform in two directions, leaves the second field component at zero and keeps every plaquette at zero. On it the B, Y and Z stages of the scheme act as the identity, so the gate exercises the P, X and S stages and covers the longitudinal, one-component part of the system. It is not a physical result. **No `MODELS.md` cell moves on any outcome.**

### The system (the author's specification, restated)

A periodic lattice of $N_x \times N_y \times N_z$ sites, in units where $\hbar$ and the lattice spacing are 1. Each site $r$ carries $z_r \in \mathbb{C}^2$ with density $\rho_r = z_r^\dagger z_r$. Each link from $r$ along axis $\mu$ carries two real fields, $A_{r\mu}$ and $E_{r\mu}$ (temporal gauge). Write $r+\mu$ for the next site along $\mu$ and $U_{r\mu} = e^{iqA_{r\mu}}$.

```math
\begin{aligned}
F_{r\mu\nu} &= A_{r\mu} + A_{r+\mu,\nu} - A_{r+\nu,\mu} - A_{r\nu} \\
j_{r\mu} &= 2\kappa \ \mathrm{Im}\left( z_r^\dagger U_{r\mu}^{*} z_{r+\mu} \right) \\
i \dot z_r &= \kappa \sum_\mu \left( 2 z_r - U_{r\mu}^{*} z_{r+\mu} - U_{r-\mu,\mu} z_{r-\mu} \right) + \lambda \rho_r z_r \\
\dot A_{r\mu} &= -E_{r\mu} \\
\dot E_{r\mu} &= \sum_{\nu \ne \mu} \left( F_{r\mu\nu} - F_{r-\nu,\mu\nu} \right) - q j_{r\mu}
\end{aligned}
```

The constraint, with $\bar\rho$ fixed at the initial spatial mean of the density:

```math
\sum_\mu \left( E_{r\mu} - E_{r-\mu,\mu} \right) = q \left( \rho_r - \bar\rho \right)
```

The free coefficients are $\kappa$, $\lambda$ and $q$. Both components carry the same charge. There is no second link group, no Skyrme term, no external drive and no relaxation.

### The preparation and the number

| Item | Value |
| --- | --- |
| Lattice | 32 by 8 by 8 |
| Coefficients | $\kappa = \lambda = q = 1/2$ |
| Amplitude and wave number | $\epsilon = 10^{-4}$, $k = 2\pi/32$ |
| Step and length | $h = 0.05$, 4,000 steps |

For $r = (a, b, c)$ with indices starting at zero, $f_r = \cos(ka)$. The initial fields are $z_r(0) = (1 + \epsilon f_r, 0)$, $A(0) = 0$, the $y$ and $z$ components of $E$ at zero, and

```math
E_{r,x}(0) = q \left[ \epsilon \frac{\sin\left(k(a + 1/2)\right)}{\sin(k/2)} + \frac{\epsilon^2}{4} \frac{\sin\left(2k(a + 1/2)\right)}{\sin k} \right]
```

so that $\bar\rho = 1 + \epsilon^2/2$ and the constraint holds at the start.

One step applies eleven exact subflows in the order P, B, X, Y, Z, S, Z, Y, X, B, P, each for $h/2$ except S for $h$:

| Stage | What it does |
| --- | --- |
| P | Advances $A$ by $-E$ times the stage length |
| B | Adds the plaquette force to $E$ |
| X, Y, Z | Evolves the covariant hopping along that axis, and adds the time integral of $-q j$ to that axis of $E$ |
| S | Multiplies $z_r$ by $e^{-ih\lambda\rho_r}$ |

The saved series, for $n = 0, \ldots, 4000$, and the reported number:

```math
d_n = \frac{\sum_r f_r \left( \rho_r(nh) - \bar\rho \right)}{\sum_r f_r^2}
\qquad
\widehat\omega = \frac{1}{h} \arccos \left( \frac{\sum_{n=1}^{3999} d_n \left( d_{n+1} + d_{n-1} \right)}{2 \sum_{n=1}^{3999} d_n^2} \right)
```

The author holds a reference file for $\widehat\omega$, salted, with SHA-256 `c20295bb54954568d5dd86fd0383a24a3c8148dca67412a464d6cd921d90ef62`, to be revealed after the independent result is recorded.

### One definition to settle before the packet

| Open point | The two readings | Default |
| --- | --- | --- |
| How an axis stage (X, Y, Z) is taken | (a) The exact flow of the whole hopping operator of that axis at fixed $A$, all bonds at once, with the exact time integral of the current added to $E$. (b) Exact flows of single bonds, applied in a stated order, reversed or not in the second half of the step | Reading (a) |

The two readings are different maps and, by a maintainer estimate, differ far above the tolerance of the comparison. The question was put to the author in the admission reply. The packet is built after the scaffold is merged: on the author's answer if one has arrived, on the default otherwise. Arithmetic is IEEE double precision unless the author states otherwise.

### The independence protocol

Run under [`CLEAN_ROOM_STANDARDS.md`](../../../../../dev_docs/CLEAN_ROOM_STANDARDS.md).

| Role | Sees | Does not see |
| --- | --- | --- |
| Designer (a maintainer) | This document and the application thread | The author's implementation, which is not public, and the reference value, of which only the hash is posted |
| Solver agent | A self-contained packet: the system, the preparation, the scheme, the outputs to save, the acceptance rules | The author's name, repository and thread, the reference hash, and every document of this repository |
| Audit agent | The same packet, plus the solver's script and outputs | The same |
| Comparison with the author's value | Done by the designer after both outputs are saved and committed, on the file the author then reveals | |

What the designer knows: during the admission review a maintainer derived the continuous-time, small-amplitude frequency of this mode,

```math
\omega^2 = \kappa^2 K^2 + 2 \lambda \bar\rho \kappa K + 2 \kappa q^2 \bar\rho , \qquad K = 2 - 2\cos k
```

and confirmed it against a numerical Jacobian of the written equations. It fixes the leading digits of the answer only: by a maintainer estimate, a second-order scheme at this step size shifts the frequency at relative order $(\omega h)^2$, far above the comparison's tolerance. The formula and its value stay out of the packet.

### Proposed checks (frozen at PLAN, before the run)

G2, G3 and G6 use the tolerances the author suggested, with the constraint residual read as the maximum over all sites and all steps. G1 applies the author's $10^{-9}$ between the two implementations. G4 and G5 are added on the maintainer side.

| ID | Check | Pass | Fail |
| --- | --- | --- | --- |
| G1 (the gate) | The solver's $\widehat\omega$ against the audit agent's, from an implementation that takes the axis stage by a different route | The two agree within $10^{-9}$ | They differ by more |
| G2 | The largest pointwise residual of the constraint over all sites and steps | Below $10^{-10}$ | At or above |
| G3 | The largest relative error of the total norm $\sum_r \rho_r$ over the run | Below $10^{-10}$ | At or above |
| G4 (the control) | A deliberately broken stepper (the current integral left out of one X stage, the only axis that carries a current on this preparation) is run through G1 to G3 | The broken stepper is rejected | It passes |
| G5 (designer side) | $\widehat\omega$ against the continuous-time linear frequency, inside a band stated at PLAN from the step size | Inside the band | Outside |
| G6 (the comparison) | After G1 to G5 are saved and committed: the author reveals the reference file, its hash is verified, and $\widehat\omega$ is compared with it at an absolute tolerance of $10^{-9}$ | Reported as agree or disagree, both numbers shown | Not a pass or fail of this task: a disagreement is a result |

No-search rule: every computed number is reported, and nothing is chosen by comparison with any target.

### Definition of done

| # | Item |
| --- | --- |
| 1 | The checks frozen in this document and committed before the run |
| 2 | Solver script and outputs saved, with a statement of which files were read |
| 3 | The audit agent's independent implementation and its per-check verdicts |
| 4 | The commitment of [`CLEAN_ROOM_STANDARDS.md`](../../../../../dev_docs/CLEAN_ROOM_STANDARDS.md) § 7 in the public record before the reveal is requested; then the hash check and the G6 comparison under § 8 (the designer's own transcription of the revealed value, mutations on both sides) |
| 5 | Method note `findings/m12_1_method_note.md`: equations first, equation-to-code map, the audit record |
| 6 | Roadmap row moved to DONE; no `MODELS.md` cell touched |

Stated at PLAN, before launch: the size of the run (wall time, the rooms' model, the parallel shape), the band of G5, and the ordering of commits and merges. The standard merges the commitment before the unseal; M10.1 declared a pushed-then-merged-once ordering as a deviation, and any such choice here is declared the same way.

### Blindspot pass (what could go wrong, checked in advance)

| Blindspot | Mitigation |
| --- | --- |
| The scheme is read differently in the room and by the author | The axis-stage question is asked before the packet is built. G6 shows both numbers, so a remaining gap is visible and is routed to the author as an author-gated question |
| The two agents share a method, so G1 passes by construction | The packet asks the audit agent for a different route to the exact axis flow (for example a Fourier transform after a gauge change, against a direct diagonalization of the ring operator) |
| The linear-theory value reaches the room | It is kept out of the packet, and the packet check scans for it |
| The reference file is revealed before the independent result is fixed | The reveal is requested only after the commitment is in the public record. The hash posted on 2026-12-13 binds the file |
| The tolerance sits below what double precision gives over 4,000 steps | G1 measures the floor between two implementations before any comparison with the author |
| The control cannot fail | G4 breaks an X stage, the one place where the current is nonzero here, and its rejection is part of the record |
| A value or a name reaches the room through this repository | The solver and the audit agent are told to read no repository document |

### Cross-links

| What | Where |
| --- | --- |
| The author's specification and offer | [Discussion #790, comment of 2026-12-13](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20352365) |
| The onboarding task | [T13](../../../../../dev_docs/tasks/t13_task_details.md) |
| The clean-room standard | [`CLEAN_ROOM_STANDARDS.md`](../../../../../dev_docs/CLEAN_ROOM_STANDARDS.md) |
| The previous certification gate of the same shape | [M10.1](../../../m10_oph/research/tasks/m10_1_task_details.md) |

### Amendment 1 (2026-12-14, before any packet was built): the author's answers

Appended, not rewritten: the plan above stands as staged, and this section records what the author answered on 2026-12-13 ([discussioncomment-20374344](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20374344)). Nothing had been built or run for this task when the answer arrived. G1 to G5 are unchanged.

| Point | What the author answered | What it changes here |
| --- | --- | --- |
| The axis stage | Reading (a), in IEEE double precision: on each axis, the exact flow of the whole covariant hopping operator at fixed $A$, all bonds at once; that axis of $E$ changes by $-q$ times the time integral of the oriented current over the same stage | The open point above is closed on reading (a), which was also the default. The restatement of the system and the scheme matches the author's words |
| Raw evolution | G2 and G3 are evaluated on the raw evolution, with no projection and no norm reset. The author's own code carries roundoff guards for "line closure and total norm" | The room's implementations take no projection and no reset, which is how G2 and G3 read above. The guards are a known difference between the two sides: if G6 shows a gap near the floor G1 measures, they are the first author-gated question |
| The G6 commitment | The salt of the reference file posted with hash `c20295bb54954568d5dd86fd0383a24a3c8148dca67412a464d6cd921d90ef62` was lost, so that commitment cannot be opened. A replacement file holds the same archived measurement with a fresh salt, SHA-256 `2343f8c43d424ae492268f4bb40ff44fcb639c3667f51a8771eb27295ff81768`. The author keeps the value and the salt private until the independent outputs are committed and the file is requested | The original commitment is recorded with its opening unavailable. G6 verifies the revealed file against the replacement hash, which was posted before any packet or independent output existed, so it binds the comparison the same way. What the record cannot show is that the replacement holds the same value as the original |

The solver and the audit agent see neither hash, as before. The blindspot row on the reveal now reads with the replacement hash, also posted on 2026-12-13.

## DEVIATIONS LOG

Not run.

## FINDINGS

Not run.
