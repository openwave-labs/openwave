# M12.1: THE CERTIFICATION GATE, blind recompute of a longitudinal density-oscillation frequency

> Roadmap row: [`../m12_roadmap.md`](../m12_roadmap.md) M12.1 (maintainer-run). Status: ✅ **DONE 2026-12-15**: G1 to G6 hold; the record is the [commitment](../findings/m12_1_commitment.md) and the [method note](../findings/m12_1_method_note.md), the review below. Staged 2026-12-13. Task source: the author's offer and written specification in the application thread, [discussion #790, the comment of 2026-12-13](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20352365). SHA-256 of that comment's `body` field exactly as the GitHub GraphQL API returned it on 2026-12-13 (UTF-8, 3,925 bytes, CRLF line endings kept, nothing canonicalized): `7447f60142dbadc8999bbd3e711a1096226e0f02247310d6948be6d78714ba76`.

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

### Amendment 2 (2026-12-14, before launch): what the plan left to be stated at PLAN

Appended, not rewritten. The plan above said the size of the run, the band of G5 and the ordering of commits and merges would be stated before launch; they are stated here, with the packet and the scripts that judge the returns. G1 to G4 and G6 are unchanged.

**The rooms.**

| Item | Value |
| --- | --- |
| Rooms | Two, headless, launched with [`clean_room_launch.sh`](../../../../../dev_docs/utils/clean_room_launch.sh) under [`CLEAN_ROOM_STANDARDS.md`](../../../../../dev_docs/CLEAN_ROOM_STANDARDS.md) § 3.4: the solver room, then the audit room. The audit room receives three of the solver's files in a `solver/` folder at its launch (`solve.py`, `results.json`, `d_series.json`; not its report or manifest), hashed and scanned for withheld words first (below), and must save its own result and control before opening them |
| Model | `claude-opus-5-5` in both rooms, passed to the launch script explicitly. The error-prone part is the exact axis flow with its link phases and the exact time integral of the current; a stage taken wrong is caught by G1 but costs a rerun |
| Interpreter | The platform's dedicated room environment, passed to the launch script explicitly: Python 3.12.14 with `numpy` 2.5.3, `scipy` 1.18.1, `sympy` 1.14.0 and `mpmath` 1.3.0, and no other project installed. The launch script refuses an interpreter that can import the platform; the library versions were read by hand |
| Shape | The two rooms run in sequence by design, since the audit room reads the solver's returns. Inside a room, one process; the computation is a few thousand sites over 4,000 steps and needs no parallel pool or GPU |
| Size | Each room session is expected to take under ninety minutes, and the whole run, copy-out included, under four hours of wall time |

**The packet.** Four files under [`../m12_1/packet/`](../m12_1/packet/): `TASK.md`, `TASK_AUDIT.md` and their two opening prompts, checked by [`../scripts/m12_1_packet_check.py`](../scripts/m12_1_packet_check.py) (output [`../data/m12_1_packet_check.json`](../data/m12_1_packet_check.json)). The check scans for withheld names and words, admits only the integers the task needs, rejects any decimal literal (with or without a leading digit) and any run of eight or more hexadecimal characters, and is mutation-tested: eight planted violations, eight caught. With `--words-only` it scans the solver's returns before the handoff to the audit room for the names of the framework, its author and this platform and for hash-like runs, after setting number tokens aside, and checks that `d_series.json` holds number strings only; tested clean on synthetic returns and red on planted names and hashes. Every hit is read and logged, and a hit that names the framework, its author or this platform, or states a recalled value, stops the handoff until it is resolved and logged as a deviation. The solver's ordinary vocabulary (density, mode, frequency and the like) is not gated on: the designer reads `solve.py` before the handoff. A hint written only with allowed integers would pass the scan; the packet itself was read for such hints by the plan's audit. The packet restates the system, the preparation and the scheme in plain notation, with the axis stage taken by reading (a) and the constraint and norm read on the raw evolution (Amendment 1).

| Withheld from both rooms | Why |
| --- | --- |
| The name of the framework, its author, this platform and the column | Independence: the implementers work from the written system alone |
| The continuous-time frequency of § "The independence protocol", its formula and its value | It fixes the leading digits of the answer |
| Both commitment hashes, the reference value and the tolerances of G1 and G6 | The comparison is done by the designer after the commitment |
| Any word naming a mode, a branch, a frequency or the physical reading of the fields (method words such as "gauge change" and "current" stay, since the task needs them) | A structural hint is a target by another route |

The two routes: the solver room is told to take each axis stage by diagonalizing the hopping matrix of each line; the audit room is told not to, and is offered a gauge change onto one closing link followed by a Fourier transform. Both rooms run the broken stepper of G4 and state, before running it, what would show it broken.

**How the returns are judged.** [`../scripts/m12_1_compare_rooms.py`](../scripts/m12_1_compare_rooms.py), written before any room opens, reads the returns and judges G1 to G5. It recomputes each room's $\widehat\omega$ from its saved series with the task's formula and requires the stated value to match within $10^{-11}$ (summation order alone moves the arccos by a few $10^{-13}$). The constraint, norm and control numbers are read as the rooms state them; to check them, the designer snapshots and hashes each room's returns at copy-out, reruns `./py solve.py` once inside the room's own sandbox, and requires the regenerated values to match the snapshot at the precision the gates read: $\widehat\omega$ within $10^{-12}$, and the same pass or fail on G2, G3 and G4 (a byte match is recorded when it holds; threaded linear algebra need not repeat bit for bit). The results file's shape is fixed in the packet. Its self-test builds synthetic returns: the clean set passes, each of six planted defects (G1, G2, G3, G4, G5 and the recompute) turns its own gate red, and a control rejected by its $\widehat\omega$ alone passes G4.

**The band of G5.** $\lvert \widehat\omega / \omega - 1 \rvert \le 5 \times 10^{-3}$, with $\omega$ the continuous-time frequency above at $\bar\rho = 1 + \epsilon^2/2$ ($\omega = 0.519215$). The step size gives $(\omega h)^2 = 6.7 \times 10^{-4}$, and a symmetric splitting is expected to shift the frequency at a fraction of that, of order $(\omega h)^2/24$; the band is far wider, so it is very unlikely to fail a correct run. It is a coarse check: it catches a missing or mis-timed S stage or a wrong sign of $\lambda$ (shifts of percent order) and does not see an error confined to the hopping term's quartic part. The nonlinear shift is of order $\epsilon^2$ and does not enter.

**Ordering, declared before launch.** No deviation from [`CLEAN_ROOM_STANDARDS.md`](../../../../../dev_docs/CLEAN_ROOM_STANDARDS.md) § 14: each step is merged before the next begins, because the comparison involves the author's file.

| # | Merged change or step | Before |
| --- | --- | --- |
| 1 | This amendment, the packet, the packet check and its output, the comparison script | the rooms open |
| 2 | The rooms run | |
| 3 | The commitment: both rooms' returns, their hashes, the environment records, the manifests, the transcript checks, and G1 to G5 by the comparison script | the file is requested |
| 4 | A comment on [discussion #790](https://github.com/openwave-labs/openwave/discussions/790) asking the author for the file | the reveal |
| 5 | The adjudication: G6 by the designer's own transcription of the revealed value, the hash checked against the replacement commitment, comparison mutations on both sides; the method note; the roadmap row | the results comment on #790 |

**Read before any gate, declared now.**

| Event | Reading |
| --- | --- |
| The audit room's transcript shows a file in `solver/` read before its step-one files and control were saved, or a step-one file changed after | G1 is not independent: reported so, and a new audit room runs from the same packet |
| The two rooms' `solve.py` and reports show the same route for the axis stage | G1 is reported as not independent, with the same remedy |
| G2 or G3 fails in one room only | That room's raw evolution differs from the other's: reported with both rooms' numbers and its `solve.py` examined; G1 and G6 are read as usual |
| G2 or G3 fails in both rooms while G1 passes and G4 rejects | A result about the raw evolution in double precision over this run, reported with both rooms' numbers: the $10^{-10}$ thresholds were the author's, and the author's own code carries roundoff guards. It is not read as an implementation failure, and G6 still runs |
| A room's regenerated values do not match its snapshot at that precision | That room's numbers are not used until the difference is explained, and the event is logged |
| An error that keeps the constraint and the norm | Not exercised by a control: the only control breaks the constraint. Such an error is caught by G1 against the other route, and by G5 when its shift reaches the band |

**Teardown.** After the commitment merges: the rooms are unlocked and deleted, with the two harness folders named after their paths; the transcripts are kept outside the repository and their SHA-256 recorded here.

## DEVIATIONS LOG

Logged as they happened on 2026-12-14; the full table, with what was done about each, is [§ 4 of the commitment](../findings/m12_1_commitment.md#4-deviations-and-disclosures-logged-as-they-happened).

| # | Event |
| --- | --- |
| 1 | Both rooms derived the continuous-time linear frequency on their own and used it as a reference for their control. The packet withheld it; each manifest states it was derived in the session, and no computed number depends on it |
| 2 | The solver room's first run command, which also wrote a log file, was refused automatically; it ran the script alone |
| 3 | The audit room's first attempt to write a helper script by shell redirection was refused automatically; it used the write tool |
| 4 | The audit room appended to its report by a shell redirection inside the room, outside the interpreter's sandbox |
| 5 | The audit room's helper script imported both rooms' scripts as modules, which left two bytecode cache folders, one of them in `solver/`; the handed-over files and the room's own step-one files are unchanged by hash |
| 6 | Both rooms read the interpreter wrapper, and the solver room also the sandbox profile; no returned file carries an absolute path |
| 7 | The audit room's report stated the wall time of its run; that phrase is redacted in the published copy, with both hashes in the commitment |

Of the six events declared in Amendment 2 ("Read before any gate"), none of the first five occurred. The sixth (an error that keeps the constraint and the norm) is not exercised by a control and cannot be shown absent; G1 and G5 found none.

## FINDINGS

### The rooms (2026-12-14): G1 to G5

The record is the [commitment](../findings/m12_1_commitment.md): what each room returned, the transcript checks, the environment, the manifests and every hash. The returns are under [`../m12_1/returns/`](../m12_1/returns/); the gates were judged by [`../scripts/m12_1_compare_rooms.py`](../scripts/m12_1_compare_rooms.py) (output [`../data/m12_1_compare_rooms.json`](../data/m12_1_compare_rooms.json)).

| Check | Verdict | Number |
| --- | --- | --- |
| G1 (the gate) | ✅ | The two routes give $\widehat\omega$ = 0.51922636505414810 (direct diagonalization) and 0.519226365055602157 (gauge change and Fourier transform): a difference of $1.454 \times 10^{-12}$, against $10^{-9}$ |
| G2 | ✅ | Largest constraint residual $1.67 \times 10^{-11}$ and $2.95 \times 10^{-14}$, against $10^{-10}$ |
| G3 | ✅ | Largest relative change of the norm $8.55 \times 10^{-12}$ and $1.18 \times 10^{-14}$, against $10^{-10}$ |
| G4 (the control) | ✅ | The broken stepper is rejected in both rooms: constraint residual $1.9 \times 10^{-4}$ |
| G5 | ✅ | Both rooms a relative $2.24 \times 10^{-5}$ above the continuous-time linear frequency, against a band of $5 \times 10^{-3}$ |
| G6 | ✅ agree | The solver room's $\widehat\omega$ is $4.585 \times 10^{-11}$ below the author's revealed 0.5192263651, against $10^{-9}$; the audit room's $4.44 \times 10^{-11}$ below (next section) |

The maintainers reran each room's script once inside its own sandbox: the results and the series came back byte-identical in both rooms.

One thing the rooms measured that the plan did not ask for: on the raw evolution, the constraint and norm residuals depend on the route's arithmetic. The diagonalization route loses about $2.2 \times 10^{-15}$ of the norm per step; extended linearly, its norm would cross $10^{-10}$ after about 47,000 steps and its constraint after about 24,000. The Fourier route stays at $10^{-14}$. The cause of the drift is the rooms' untested hypothesis.

The session transcripts stay outside the repository, on the maintainers' machine. Their SHA-256, recorded here as Amendment 2 asks:

| Transcript | SHA-256 |
| --- | --- |
| solver | `7a6c475b21f3fdb7379d1c9499285d386a5d6c4dc63ab5d3a9753831cad4299a` |
| audit | `8e7586b6ca72ca52c27e5b4ebf968e534ecc7570dca1d733756081348f196af8` |

### G6 and the close-out (2026-12-15)

The file was requested on [discussion #790](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20395684) on 2026-12-14, after the commitment was merged as `6da04e3b`. The author attached `L47-reference-v2.txt` to a [reply](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20426195) on 2026-12-15; its bytes are kept as received at [`../m12_1/reference/L47-reference-v2.txt`](../m12_1/reference/L47-reference-v2.txt). Judged by [`../scripts/m12_1_g6_compare.py`](../scripts/m12_1_g6_compare.py) (output [`../data/m12_1_g6_compare.json`](../data/m12_1_g6_compare.json)), under § 8 of the commitment:

| Step | Result |
| --- | --- |
| Hash | SHA-256 of the bytes as received equals the replacement commitment `2343f8c4…81768` (Amendment 1) |
| Screen | `check_pr_safety.py --paths`: no finding; the file was read as bytes, nothing executed |
| Transcription | `0.5192263651`, typed by hand from a hex dump and checked against the parsed value |
| G6 | ✅ agree: solver room 0.51922636505414810, difference $-4.585 \times 10^{-11}$; audit room beside it 0.519226365055602157, difference $-4.440 \times 10^{-11}$; tolerance $10^{-9}$; not at the edge |
| Pins | each room's `results.json` matches its hash in § 7 of the commitment, and the solver's value is the one declared in § 8 |
| Mutations | eight, all caught: the author's value and the solver's value each moved by $\pm 2 \times 10^{-9}$, one byte of the file changed, a transcription off in the last digit, each room's `results.json` with its value altered |

Read after the reveal and not declared before it: the author's value is written to ten significant digits, half a unit in its last place is $5 \times 10^{-11}$, and both rooms' values lie within it, so the comparison resolves agreement to that precision and no further. The author's round-off guards (Amendment 1) are not in question at the G6 tolerance; an effect of them below about $10^{-10}$ is beyond what the file can show. The method is in the [method note](../findings/m12_1_method_note.md), with the run's [receipt](../data/m12_1_receipt.json).

Teardown, as Amendment 2 declared: after the commitment merged on 2026-12-14, both rooms were unlocked and deleted with their two harness folders. [`CLEAN_ROOM_STANDARDS.md`](../../../../../dev_docs/CLEAN_ROOM_STANDARDS.md) § 10 deletes a room only after the write-up, so this is a departure, disclosed as deviation 8 of the method note; no detail of the write-up needed the rooms. The transcripts, their SHA-256 recorded above, are kept in the run's checkpoint folder in the maintainers' local checkout, outside the tracked tree and kept after close, and that disk is covered by the maintainers' local backups.

## TASK REVIEW (2026-12-15)

Task Duration: 28:45 (from 2026-12-14 11:19 to 2026-12-15 16:04 EST; most of it waiting for the author's file)
Usage Cap Triggered: NO

Approved by the maintainer on 2026-12-15.

| Result | Outcome |
| --- | --- |
| ✅ G1 to G5 | Merged in the commitment (#805) before the file was requested; unchanged |
| ✅ G6 hash | The revealed file matches the replacement commitment |
| ✅ G6 comparison | Agree: the solver room's $\widehat\omega$ is $4.585 \times 10^{-11}$ from 0.5192263651, against $10^{-9}$; the audit room's $4.44 \times 10^{-11}$ |
| ✅ Mutations | Eight of eight caught |
| ✅ Record | Method note, comparison script and output, receipt, the file as received (#807) |

| Issue | Handling |
| --- | --- |
| ⚠️ The rooms were deleted before the write-up, against [`CLEAN_ROOM_STANDARDS.md`](../../../../../dev_docs/CLEAN_ROOM_STANDARDS.md) § 10 | Disclosed as deviation 8 of the method note; no detail of the write-up needed the rooms |
| ⚠️ The receipt was written at close from the record | Disclosed in the method note, § 6 |
| ✅ The adversarial audit, two passes | No verdict changed; every finding folded in or answered, in the method note, § 7 |

Action needed: none for this task. The results go to the author on [discussion #790](https://github.com/openwave-labs/openwave/discussions/790); later rows are the author's.

**Findings.** Two clean rooms that saw neither the author's code nor the value reproduced the author's frequency to within $5 \times 10^{-11}$, against a tolerance of $10^{-9}$. That certifies the written equations and stepping scheme against the author's implementation on this preparation; no `MODELS.md` cell moves.

**Research docs created/updated.**

| Doc | Role |
| --- | --- |
| [`m12_1_task_details.md`](m12_1_task_details.md) | This record: the plan, the amendments, the findings, this review |
| [`m12_1_commitment.md`](../findings/m12_1_commitment.md) | The rooms' returns and G1 to G5, before the reveal |
| [`m12_1_method_note.md`](../findings/m12_1_method_note.md) | The equations, the code map, G1 to G6, what was not computed, the audit record |
| [`m12_1_g6_compare.py`](../scripts/m12_1_g6_compare.py), [`m12_1_g6_compare.json`](../data/m12_1_g6_compare.json) | G6 and its output |
| [`m12_1_receipt.json`](../data/m12_1_receipt.json) | What ran |
| [`m12_roadmap.md`](../m12_roadmap.md) | The row in DONE |

**Results post (2026-12-15).** The results of this task were posted on [discussion #790](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20433628) on 2026-12-15.
