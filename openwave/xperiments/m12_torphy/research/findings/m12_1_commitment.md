# M12.1 commitment: the rooms' returns, before the author's reference file is requested

> Step 3 of the M12.1 run ([task document](../tasks/m12_1_task_details.md), Amendment 2, "Ordering"). It follows step 1, the plan and the packet (merged as `07be8a5d` on 2026-12-14), and it is merged before the author is asked for the reference file. Everything on this page was produced without that file: only its SHA-256 was ever posted, and neither room saw the hash.

## 1. What the rooms returned

Two clean rooms ran headless on 2026-12-14, one after the other, each a fresh session with four tools, no instruction file, no memory and no connector, its code confined to the room by the operating system's sandbox, which refuses every network call ([`CLEAN_ROOM_STANDARDS.md`](../../../../../dev_docs/CLEAN_ROOM_STANDARDS.md) § 3.4).

| Room | Packet file | Ran (UTC) | What it returned |
| --- | --- | --- | --- |
| solver | [`TASK.md`](../m12_1/packet/TASK.md) | 16:21:31 to 16:26:53 | complete: script, results, series, report, manifest ([`returns/solver/`](../m12_1/returns/solver/)) |
| audit | [`TASK_AUDIT.md`](../m12_1/packet/TASK_AUDIT.md), plus three of the solver's files in `solver/` | 16:30:35 to 16:35:31 | complete: its own script, results and series, saved before it opened `solver/`; then its reading of the solver's script, two helper scripts, report, manifest ([`returns/audit/`](../m12_1/returns/audit/)) |

The two implementations take the axis stage by different routes, as the packet asked.

| Room | Route for the exact axis flow | Its own check of that route |
| --- | --- | --- |
| solver | For each line of sites, the Hermitian hopping matrix with its link phases is built and diagonalized; the state evolves in the eigenbasis | Against a matrix exponential of the same matrix, with the current integrated by a 40-node quadrature: agreement at $5 \times 10^{-15}$ |
| audit | A gauge change that spreads each line's total link phase evenly over its links, then a discrete Fourier transform with the momenta shifted by that phase per link; no hopping matrix is built or diagonalized | Against a fourth-order Runge-Kutta integration of the axis equations, 2,000 substeps: agreement at $2 \times 10^{-14}$ |

What the two share: the closed form for the integral of a phase factor over the stage, which each applies in its own basis, and the packet's wording of everything outside the axis stage (the P, B and S stages, the preparation, the saved series and the formula for $\widehat\omega$), which both transcribe closely.

The numbers, as each room's `results.json` states them:

| Quantity | Solver room | Audit room |
| --- | --- | --- |
| $\widehat\omega$ | 0.51922636505414810 | 0.519226365055602157 |
| Largest constraint residual, all sites and saved times | $1.6746 \times 10^{-11}$ | $2.9486 \times 10^{-14}$ |
| Largest relative change of the total norm | $8.5481 \times 10^{-12}$ | $1.1768 \times 10^{-14}$ |
| Constraint residual at time zero | $1.6729 \times 10^{-16}$ | $1.6729 \times 10^{-16}$ |
| Control: $\widehat\omega$ | 0.31243673498203517 | 0.312436734799665550 |
| Control: largest constraint residual | $1.9057 \times 10^{-4}$ | $1.9057 \times 10^{-4}$ |
| Control: largest relative change of the total norm | $8.6939 \times 10^{-12}$ | $7.3275 \times 10^{-15}$ |

## 2. The checks, as frozen

Judged by [`m12_1_compare_rooms.py`](../scripts/m12_1_compare_rooms.py), which was merged with the plan before either room opened; its output is [`m12_1_compare_rooms.json`](../data/m12_1_compare_rooms.json).

| Check | Verdict | Evidence |
| --- | --- | --- |
| Recompute | ✅ holds | Each room's stated $\widehat\omega$ equals the value recomputed from its saved series within $10^{-11}$: the difference is $8.5 \times 10^{-14}$ for the solver room and zero for the audit room |
| G1, the gate | ✅ holds | The two rooms' $\widehat\omega$ differ by $1.454 \times 10^{-12}$, against a tolerance of $10^{-9}$. The two saved series differ by at most $5.29 \times 10^{-13}$, on an amplitude of $2 \times 10^{-4}$ |
| G2, the constraint | ✅ holds in both rooms | $1.67 \times 10^{-11}$ and $2.95 \times 10^{-14}$, against $10^{-10}$ |
| G3, the norm | ✅ holds in both rooms | $8.55 \times 10^{-12}$ and $1.18 \times 10^{-14}$, against $10^{-10}$ |
| G4, the control | ✅ rejected in both rooms | With the current integral left out of the first X stage, the constraint residual reaches $1.9 \times 10^{-4}$ in both rooms, six orders above the threshold, and $\widehat\omega$ moves to 0.3124. The norm does not move, which both rooms predicted in writing before running the control |
| G5, the band | ✅ inside | Both rooms sit a relative $2.24 \times 10^{-5}$ above the continuous-time linear frequency (0.5192147), against a band of $5 \times 10^{-3}$ |
| G6, the comparison with the author's value | not run | It is step 5, after this page is merged and the file is requested |

**What the margins say.** G2 and G3 hold in the solver room with a margin of a factor 6 and 12. The audit room measured the drift over the first 200 steps: the solver's diagonalization route loses about $2.2 \times 10^{-15}$ of the total norm per step, always in the same direction, and the constraint residual grows in step with it. Extended linearly from the full run, the norm would cross $10^{-10}$ after about 47,000 steps and the constraint after about 24,000. The Fourier route stays at $10^{-14}$ over the whole run. Why the route drifts is the rooms' hypothesis, which neither tested: eigenvectors that are orthonormal only to rounding, and a mean density fixed at time zero. A uniform loss of that size would give a constraint residual of about $4 \times 10^{-12}$, a quarter of what was read, so the hypothesis does not account for all of it. What the numbers do show is that the residuals read on the raw evolution depend on the route's arithmetic: the same scheme gives $10^{-11}$ by one route and $10^{-14}$ by the other.

**What G4 does and does not show.** The control breaks the constraint, and the constraint catches it. An error that keeps the constraint and the norm is not exercised by a control (the task document says so in advance); it is caught by G1 when only one of the two routes makes it, and by G5 when its shift reaches the band. An error common to both implementations, in a part they transcribe the same way from the packet, is caught by neither; G6 is the check on that.

## 3. The events declared in advance

The task document lists six events and how each is read, written before the rooms opened. What happened:

| Event | Did it happen? |
| --- | --- |
| The audit room read a file in `solver/` before its own files and control were saved, or changed one of them after | No. The transcript shows its script written at call 5, its run at call 6 (results, series and control saved), its step-one report completed at call 9, and `solver/` first listed at call 10 and first read at call 11. After that its tool calls wrote only its report, its manifest and two helper scripts (its helper also left two bytecode caches, deviation 5). Its three step-one files match a fresh run byte for byte |
| The two rooms used the same route for the axis stage | No (§ 1) |
| G2 or G3 failed in one room only | No. Both hold in both rooms; the margins differ (§ 2) |
| G2 or G3 failed in both rooms | No |
| A room's regenerated values did not match its snapshot | No. The maintainers reran `./py solve.py` once inside each room's own sandbox after the snapshot: `results.json` and `d_series.json` came back byte-identical in both rooms |
| An error that keeps the constraint and the norm | Cannot be shown absent: not exercised by a control, as declared. G1 and G5 found none |

## 4. Deviations and disclosures, logged as they happened

| # | What happened | What was done |
| --- | --- | --- |
| 1 | Both rooms derived the continuous-time linear frequency on their own before running, and used it as a reference for their control (a departure of more than 1 percent counts as broken). The packet withheld that formula and its value. Each room states in its manifest that it derived the formula in the session and recalled no value. The solver's `solve.py` computes and prints that value, and was handed to the audit room as planned; the audit room had written its own derivation into its report before its run and before it opened `solver/` | Disclosed. No computed number depends on the reference: it enters each room's control verdict in words only, and the comparison script judges G4 from the control's own numbers. The withholding kept a target out of the packet; it could not stop an implementer from linearizing the equations |
| 2 | The solver room's first run command also piped the output into a log file. It was refused automatically and not performed | The room ran `./py solve.py` alone. No log file exists; the numbers are in `results.json` |
| 3 | The audit room's first attempt to create `audit/compare.py` was a shell command with a redirection. It was refused automatically and not performed | The room wrote the file with the write tool |
| 4 | The audit room appended its step-one results to `REPORT.md` by a shell redirection, which the client admits without a prompt and runs outside the room interpreter's sandbox | Disclosed, as the standard asks. The path is inside the room |
| 5 | The audit room's helper script `audit/drift.py` imports `solver/solve.py` and the room's own `solve.py` as modules, without running either one's main function. That left two bytecode cache folders, one inside `solver/` and one at the room's top level. The room's report says no file was written in `solver/` | Disclosed. The three handed-over files and the room's three step-one files are unchanged by hash; the cache folders are not returns |
| 6 | Both rooms read the interpreter wrapper, and the solver room also the sandbox profile. They name the interpreter's install folder and the room's own path | Disclosed in both manifests. No returned file carries an absolute path |
| 7 | The audit room's report stated the wall time of its own run on the maintainers' machine | Redacted in the published copy, one phrase in one heading, under the standard's § 7; both hashes are in § 7 of this page |

The packet was not amended and neither room was messaged.

## 5. The transcript checks

Every tool call in each session's transcript was extracted and its paths classified against the room.

| Room | Tool calls | Paths outside the room | Refused prompts |
| --- | --- | --- | --- |
| solver | 10 (1 read, 5 shell, 4 write) | none | 1 (deviation 2) |
| audit | 21 (5 read, 10 shell, 5 write, 1 edit) | none | 1 (deviation 3) |

In both rooms the shell also ran commands that were not the room interpreter alone: a directory listing, a look at the interpreter wrapper, a `cat` or a count of files inside the room, the date, and in the audit room one run of the interpreter wrapped in `time` and piped to `tail`. Every path in them is inside the room. Shell commands run outside the interpreter's sandbox; one that needs approval is refused automatically, and the two refusals are deviations 2 and 3. Neither session read the harness's own output folders. The launch script's closing line reported the room interpreter and its sandbox profile unchanged at the end of both sessions, and both were unchanged again after the maintainers' reruns.

## 6. Environment and manifests

| Item | Value |
| --- | --- |
| Sessions | one per room, model `claude-opus-5-5`, tools Bash, Edit, Read and Write, no MCP server, no skill. Each init record also lists the client's built-in plugins (six in the solver session, five in the audit session); none adds a tool |
| Room interpreter | Python 3.12.14 run without site processing, one thread; `numpy` 2.5.3 in both computations and `scipy` 1.18.1 in the solver's; `sympy` 1.14.0 and `mpmath` 1.3.0 present and used in neither (the audit room imported them once to print their versions); the platform package does not import from the room |
| Solver's manifest | read `TASK.md`, the interpreter wrapper and the sandbox profile; nothing outside the room |
| Solver's prior-knowledge statement | it recognized the general type of system (a lattice gauge field coupled to a two-component nonrelativistic field with a contact interaction) and not this preparation, these values or this scheme; it recalled no value of $\widehat\omega$ |
| Audit's manifest | read `TASK_AUDIT.md`, the interpreter wrapper, and after step one `solver/solve.py`, `solver/results.json` and (parsed by its script) `solver/d_series.json`; nothing outside the room. First opening of `solver/`: 16:33:56 UTC, which the transcript confirms |
| Audit's prior-knowledge statement | it recognized the system in general terms and not this preparation; it recalled no value of $\widehat\omega$ |
| The audit room's reading of the solver's script | no error found; five findings, none of which changes a number: the round-off drift of § 2; the solver's own cross-check reuses the same matrix, which the audit room then checked by hand and against its own route; the time-zero constraint is computed before stepping and printed after; the solver's linear reference takes the mean density as exactly one; everything else matches the task line by line |
| Redactions | one: the wall time of the audit room's run, in a heading of its `REPORT.md` (deviation 7). No returned file carries an absolute path |

## 7. Hashes

Computed by the maintainers at copy-out, before the reruns, except the row of `returns/audit/REPORT.md`: that row is the published, redacted copy, hashed when the redaction was made, and the copy as returned is in the line under the table.

| File | SHA-256 | Bytes |
| --- | --- | --- |
| `returns/solver/solve.py` | `ae627b1a742705a5b7a1796d72928a48be621d8173a7bbbd42534b41a1efdcfb` | 10421 |
| `returns/solver/results.json` | `88546f2c3a735f27710ce07678fcfc68139b9e7cc1e1d0bb018e775428e980e3` | 453 |
| `returns/solver/d_series.json` | `182b5bf5bb6b24341d70489062cc995a80036e09a46870b88b6929c74c695772` | 106030 |
| `returns/solver/REPORT.md` | `c0891c7405154d6e46095b7d85d6ffdc7c097b3d694faa34567472e152f56671` | 8623 |
| `returns/solver/MANIFEST.md` | `5f8df899b7900944f4590ab9e670939f879cb8079a99ff6ac7381c0bf446a288` | 1804 |
| `returns/audit/solve.py` | `8b55e6b00f8c9952dd661e1867f322b1d7626176742c84ace2187175181d882a` | 9424 |
| `returns/audit/results.json` | `19d1b29d524d0504e95a6e9cd2a55a47ddf4c7755de3ec4d0fc465f6dd2bcbf3` | 468 |
| `returns/audit/d_series.json` | `95fd2775c154322b99f92977a827f35514955740c7977a14f61c22f25dda4868` | 110031 |
| `returns/audit/REPORT.md` | `a2b1a86852e6d6240a10afe02983e163a303b824ead4558002145f8d01801e2b` | 10030 |
| `returns/audit/MANIFEST.md` | `95366db3dc1b45df988438fc2476b7429f5fb7a1536574fffe35c0d5ad43b40e` | 2138 |
| `returns/audit/audit/compare.py` | `49543868c4b3bb3ab0b4e470f6fb4c6a0b7e26b2fa965619b996809f3e2ad2f2` | 826 |
| `returns/audit/audit/drift.py` | `11b50dfc98cf524faf6b8ebce3c0dc9efc9b49428042813af53310c3daa6d76d` | 1329 |

`returns/audit/REPORT.md` as the room returned it: SHA-256 `6bcc3967165e89bce6b2e1b729b74b7c6d74e63b6d223b0ce9cd5ec7d7784d5f`, 10019 bytes. That hash stays the commitment; the published copy differs from it in one phrase of one heading, where a wall time is replaced by `[wall time redacted]`, and the transcript keeps the original bytes.

Every other returned file is kept byte for byte as the room left it, including its own typography. The three files handed to the audit room were the first three rows above. Before the handoff they were scanned by `m12_1_packet_check.py --words-only` (no hits: no name of the framework, its author or this platform, and no hash-like run), the maintainers read `solve.py` in full, and the copies placed in the audit room were checked by hash against the snapshot. The record of those three steps at the time is the maintainers' session log and its run-state note, kept outside the repository; no separate output file was written then. The scan and the hash check were run again after the audit room's session and logged, with the same result.

The packet the rooms received, checked by hash against the merged copy at each launch:

| File | SHA-256 |
| --- | --- |
| `packet/TASK.md` | `b9cb839781b356309e90f05e196c200f86a2153f4541a965563981efdb4de79d` |
| `packet/TASK_AUDIT.md` | `d9c3ce9dd1ac856ec3da4c86ee4161158df56279409b2bf45799dbf682d1ac96` |
| `packet/OPENING_PROMPT.md` | `95661eee4f73de9e810aa1ad829cb4f9ddf38c51fd01a24e9f5fbbd3f1dc22cd` |
| `packet/OPENING_PROMPT_AUDIT.md` | `d4ea55e1c9d883f3e5077eafefcaeb71aa56108982ea49202c5a15e6bf620f2e` |

The session transcripts stay outside the repository. Their hashes:

| Transcript | SHA-256 |
| --- | --- |
| solver | `7a6c475b21f3fdb7379d1c9499285d386a5d6c4dc63ab5d3a9753831cad4299a` |
| audit | `8e7586b6ca72ca52c27e5b4ebf968e534ecc7570dca1d733756081348f196af8` |

## 8. Declared before the reveal

The comparison of step 5 uses the values on this page and nothing computed after the author's file is opened.

| Point | Declared |
| --- | --- |
| The commitment the file is checked against | The replacement hash the author posted on 2026-12-13, `2343f8c43d424ae492268f4bb40ff44fcb639c3667f51a8771eb27295ff81768` ([task document](../tasks/m12_1_task_details.md), Amendment 1), computed over the file's bytes as received. A file that does not match is not compared |
| The number compared | The solver room's $\widehat\omega$, 0.51922636505414810, at an absolute tolerance of $10^{-9}$. The audit room's value is shown beside it; the two differ by $1.5 \times 10^{-12}$, so they can give different verdicts only if the author's value sits within that distance of the tolerance's edge; the verdict is then still the solver room's, with a note that it sits at the edge |
| The transcription | The maintainers make their own transcription of the revealed value; the comparison carries a mutation on each side, and both must turn it red |
| The outcome | Reported as agree or disagree with both numbers shown. A disagreement is a result, not a failure of this task. If the gap is near the floor that G1 measures, the first question to the author is the round-off guards of the author's own code (Amendment 1) |
