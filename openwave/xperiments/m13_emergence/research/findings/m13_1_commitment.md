# M13.1 commitment: the rooms' returns, before any comparison with the author's values

> Step 3 of the M13.1 run ([task document](../tasks/m13_1_task_details.md), Amendment 2, "Ordering"). It follows step 1, the plan, the packet and the judging script (merged as `cd7a9650` on 2026-12-22), and it is merged before any value of the author is transcribed or compared (step 4). The author's values have been public since before the run and the designer has seen them; the rooms had no network and were told of no outside value.

## 1. What the rooms returned

Three clean rooms ran headless on 2026-12-22, each a fresh session with four tools, no instruction file, no memory and no connector, its Python code confined to the room by the operating system's sandbox, which refuses every network call ([`CLEAN_ROOM_STANDARDS.md`](../../../../../dev_docs/CLEAN_ROOM_STANDARDS.md) § 3.4). Each session still received the client's standard context, which includes the account's email address, the date and the room's path; the manifests report nothing in it about the problem. The plan has two rooms; the third is explained in § 3.

| Room | Packet file | Ran (UTC) | What it returned |
| --- | --- | --- | --- |
| solver | [`TASK.md`](../m13_1/packet/TASK.md) | 20:25:31 to 20:30:15 | complete ([`returns/solver/`](../m13_1/returns/solver/)) |
| audit | [`TASK_AUDIT.md`](../m13_1/packet/TASK_AUDIT.md), plus three of the solver's files in `solver/` | 20:31:02 to 20:37:19 | complete: its own computation, saved before it opened `solver/`, then its reading of the solver's files ([`returns/audit/`](../m13_1/returns/audit/)) |
| second solver | [`TASK.md`](../m13_1/packet/TASK.md), the same bytes | 20:31:33 to 20:37:32 | complete ([`returns/solver_2/`](../m13_1/returns/solver_2/)) |

The solver and audit rooms used different routes, as the packet asked.

| Part | Solver room | Audit room |
| --- | --- | --- |
| The two coupled equations | Collocation (`solve_bvp`): an adaptive base mesh, then every interval halved four times | Newton's method on a fixed multi-element Chebyshev grid of degree 12, in an implementation of its own |
| The stiffness `K` | Sixth-order second difference of the energy along the shear, step 0.04, the field $w$ re-solved in Fourier space | Second derivative taken analytically, then one linear radial equation; checked by a momentum-space integral |
| The part of set B outside the box | A series in $1/r^2$ from the edge value of $F$ | A series in $F$ from the edge value of $F$ |

All three rooms checked the packet's formula for the density and its two radial equations against the functional with `sympy` and found no difference. That check confirms that the printed equations belong to the printed functional. It says nothing about the reduction to the equation for $s$ and the two inertia integrals, which the packet states and no room derives.

The numbers, rounded here to 13 significant digits; each `results.json` holds them as stated. The packet's neutral names are kept: `T1` is the pion gradient energy, `I_a` and `I_b` the pion and toroidal parts of the inertia, `K` the shear stiffness, `N` the integral of the density.

| Quantity | Solver room | Audit room | Relative difference |
| --- | --- | --- | --- |
| Set A: `E` | 26.75167528616 | 26.75167528616 | $3.3 \times 10^{-15}$ |
| Set A: `I_a` | 0.9191949115202 | 0.9191949115193 | $9.8 \times 10^{-13}$ |
| Set A: `I_b` | 0.7016381282106 | 0.7016381282102 | $5.5 \times 10^{-13}$ |
| Set A: `I_a + I_b` | 1.620833039731 | 1.620833039730 | $8.0 \times 10^{-13}$ |
| Set B: `E` | 25.48946500371 | 25.48946500371 | $1.5 \times 10^{-13}$ |
| Set B: `T1` | 15.83327575400 | 15.83327575399 | $4.4 \times 10^{-13}$ |
| Set B: `K` | 35.16288407049 | 35.16288428345 | $6.1 \times 10^{-9}$ |

`K` exceeds twice `T1` (31.67) in all three rooms.

## 2. The checks, as frozen

Judged by [`m13_1_compare_rooms.py`](../scripts/m13_1_compare_rooms.py), merged with the plan before any room opened and unchanged since; its output is [`m13_1_compare_rooms.json`](../data/m13_1_compare_rooms.json). To run it on a fresh clone, first unpack the profiles: `gunzip -k` on the `profiles.json.gz` of `returns/solver/` and `returns/audit/`.

| Check | Verdict | Evidence (the larger of the two rooms) |
| --- | --- | --- |
| Recompute | ✅ holds | The maintainers' own integrals of the saved profiles give back every reported value of sets A and B: within $6.1 \times 10^{-9}$ on `K` (limit $10^{-4}$) and within $1.4 \times 10^{-10}$ on the others (limit $10^{-6}$). The control and the refinement levels have no saved profiles and are read as stated |
| Equations | ✅ hold | Each printed equation, multiplied by $r^2$, is met at the saved points within $6.2 \times 10^{-9}$ (limit $10^{-4}$) |
| G1, the gate | ✅ holds | The table of § 1: at most $9.8 \times 10^{-13}$ on the energies and inertias (limit $10^{-6}$), $6.1 \times 10^{-9}$ on `K` (limit $10^{-4}$) |
| G2, the baryon number | ✅ holds | The stated `N`: $\lvert N - 1 \rvert$ at most $1.0 \times 10^{-13}$ (limit $10^{-6}$); see § 3 on what it is worth |
| G3, the identities | ✅ hold | At most $8.3 \times 10^{-13}$ relative (limit $10^{-6}$) |
| G4, refinement | ✅ holds | The last step in mesh moves an output by at most $2.1 \times 10^{-10}$, the last step in box by at most $1.6 \times 10^{-13}$ |
| G5, the control | ✅ rejected in both rooms | With $c$ replaced by $\frac{9}{10} c$ in the $F$ equation only, the scaling identity is missed by 0.1111, the declared $1/9$; `N` and the constraint identity hold, as declared |
| G6, the comparison with the author's values | not run | It is step 4, after this page is merged |

**The one difference larger than rounding.** The two values of `K` differ by $2.1 \times 10^{-7}$. The audit room traced it: applied to the audit room's own solution, the solver's difference formula at step 0.04 misses the analytic value by the same $2.13 \times 10^{-7}$. The error shrinks 61-fold when the step is halved, near the 64 a sixth-order formula gives. So the solver room's `K` carries a known step error in its ninth digit, four orders of magnitude inside the tolerance. The solver room's script also computed an analytic value, 35.1628842835, which its report and log give and its `results.json` does not. The audit room counts that as a departure from the packet, which asks for both numbers when two routes disagree. It also found the outside part of `T5` in set B formally wrong in the solver's script: a surface term of about $10^{-17}$ is missing. Neither point changes a reported digit of any other output.

**What the control does and does not show.** It breaks the scaling identity, and the scaling identity catches it, while the energy moves by only 0.14 percent. An error that keeps the identities and the equations is not exercised by a control, as the task document says in advance.

## 3. The events declared in advance

The task document lists its events and how each is read, written before the rooms opened.

| Event | Did it happen? |
| --- | --- |
| The audit room read a file in `solver/` before its step one was saved, or changed a step-one file after | No. Its script was written at call 4, its results and profiles saved by the run at call 7, its step-one report at call 11; the first read in `solver/` is call 14. No later call writes the script, the results or the profiles. Call 21 appends the step-two section to `REPORT.md`, as the packet asks; the step-one text above it is unchanged from call 11, byte for byte. The folder's file names and sizes were listed at its first call |
| The two rooms used the same route | No (§ 1). The solver room also ran an analytic `K` as a cross-check of its reported one |
| A room reported that the printed equations do not follow from the functional | No |
| A room found more than one solution, or none | No. The solver room started from one guess per set and the audit room from the best of 25 trial profiles. The second solver room started from 24 profiles per set and reached one solution each time. None of this proves uniqueness |
| G1, G2, G3, G4, the equations or the recompute failed | No |
| The control did not converge, or showed another signature | No |
| The names scan of the solver's three files found something | No hits. The maintainers also read `solve.py` in full before the handoff |
| A return was missing, malformed or carried an extra text field | No |
| The designer's rerun did not regenerate a room's numbers | No. `./py solve.py`, rerun once in each room's own sandbox after the snapshot, gave `results.json` and `profiles.json` byte for byte in all three rooms |
| A manifest said the room recognized the system or recalled a requested value | **Yes, both; see below** |

**Recognition.** All three rooms recognized the system as the Adkins-Nappi model, a soliton stabilized by a vector field coupled to the baryon density. None recognized the two parameter sets.

**The recalled value.** The solver room's manifest says that "No requested value other than `N` was recalled from memory": it knew beforehand that `N = 1` for these boundary conditions. The plan's rule for that event is "A recalled value makes that room's agreement on that output no evidence, and a new room runs." It was applied as written: a second solver room ran from the same packet, beside the audit room. Logged in the maintainers' run notes, which are not published, before that room opened: the first solver room stays the room of record whatever the second returns, since `N` enters neither G1 nor G6; and no further room would run if the second said the same, because `N = 1` follows from the boundary conditions printed in the packet. The second room states that it recalled no value, and that it knew `N = 1` "by argument". The audit room states that it expected `N = 1` in advance and recalled none of the other requested values. The clause can be read to cover that room too. No second audit room ran: this was decided after its manifest was read, on the reason logged earlier for the solver rooms, that every implementer can know `N = 1` from the packet.

So no room's stated `N` is counted as evidence of agreement. The frozen script's G2 does read the stated `N`. Beside it, the maintainers' own integral of the saved profiles, with the part outside $r = 20$ added from the edge value of $F$, gives $\lvert N - 1 \rvert$ at most $1.3 \times 10^{-13}$ in all three rooms.

**The second solver room agrees.** Put in the solver room's place, it passes every check of the frozen script (output [`m13_1_compare_rooms_solver_2.json`](../data/m13_1_compare_rooms_solver_2.json), where the key `solver` holds the second solver room; to repeat it, copy `returns/solver_2/` over `returns/solver/` in a scratch copy). Against the audit room it differs by at most $1.9 \times 10^{-12}$ on every reported total except `K`, and by $2.1 \times 10^{-11}$ on `K`, which it differenced at step 0.02. Its equation route is collocation, like the first solver's, so it is a repeat of that route, not a third one. Its solver never reported success on its fixed meshes, because the residual tolerance it had set ($10^{-10}$) was not reached; its report says so and accepts the solution on convergence, the identities and a residual check. The frozen equations check passes on its profiles.

## 4. Deviations and disclosures

| # | What happened | What was done |
| --- | --- | --- |
| 1 | A third room ran that the plan names only as a remedy | § 3. All three rooms are reported |
| 2 | The audit room and the second solver room ran at the same time, not in sequence | Neither depends on the other. The Python code of each is sandboxed to its own folder, and the transcripts show no shell path outside it |
| 3 | Each room had two shell commands refused automatically and not performed (writing a script by a long shell command; copying, hashing or deleting files) | The rooms wrote their files with the write tool. Scratch files they could not delete stay in the returns (`ver.py`) |
| 4 | Each room ran shell commands outside the interpreter's sandbox: listings, `cat` of its own files, small writes by redirection | Every path in them is inside the room |
| 5 | Each room ran one short `./py -c` command to test the interpreter or print versions; the packet says to run code only as `./py <script>` | Disclosed. Only the second solver room's manifest lists it. No result depends on it |
| 6 | The solver room ran its script once, removed an unused function, and ran it again; its report says the printed logs agree | The returned files are those of the final script, and regenerate from it byte for byte |
| 7 | The audit room ran its main stage once without the control before the full run. Its control criterion was written before both | The script did not change between the two |
| 8 | The solver room's manifest named the install path of the interpreter | Redacted in the published copy, under the standard's § 7; both hashes are in § 7 below |
| 9 | Each `profiles.json` is slightly over the repository's 1 MB cap | Published compressed; the hash of the uncompressed bytes is the commitment |
| 10 | Python bytecode caches were left in the audit and second solver rooms | Not returns, not published |

The packet was not amended and no room was messaged.

## 5. The transcript checks

Every tool call in each session's transcript was extracted and its paths classified against the room.

| Room | Tool calls | Paths outside the room | Refused |
| --- | --- | --- | --- |
| solver | 17 (9 shell, 5 write, 3 edit) | none opened; its manifest names one (deviation 8) | 2 |
| audit | 22 (14 shell, 5 write, 3 read) | none | 2 |
| second solver | 18 (9 shell, 7 write, 2 edit) | none | 2 |

No session read the harness's own output folders. The launch script reported the room interpreter and its sandbox profile unchanged at the end of each session, and both were unchanged after the maintainers' reruns.

## 6. Environment

| Item | Value |
| --- | --- |
| Before the first launch | The canary pair of the standard's § 3.3: a plain session quoted a line of the user's instruction file, the restricted one answered NONE. The launch script's probes all passed in its setup-only mode |
| Sessions | One per room, model `claude-opus-5-6`, client 2.1.356, tools Bash, Edit, Read and Write, no MCP server, no skill. Each init record also lists seven of the client's built-in plugins; none adds a tool |
| Room interpreter | Python 3.12.14, one thread, `numpy` 2.5.3, `scipy` 1.18.1, `sympy` 1.14.0, `mpmath` 1.3.0; the platform package is not present |

## 7. Hashes

SHA-256, computed by the maintainers at copy-out, before the reruns and before anything was edited, except the first row.

| File in `returns/` | SHA-256 | Bytes |
| --- | --- | --- |
| `solver/MANIFEST.md` | `af66b75112c9144c5ec0155f6762c27b11878f11de1ec538a7e47ef34de79f51` | 1918 |
| `solver/REPORT.md` | `63b2b94827473b81fbd60d2708ad28960d6cff7722d74fd67acc688abba02cc9` | 10088 |
| `solver/check_equations.py` | `5768517c0a37e96ab87cdd9d1b0f81bc2a09df03edab0b374a830e37b3fdae3c` | 2143 |
| `solver/check_outputs.py` | `5e75759fb2156bde6315852e5e119958f5058c324f53df8c8f88e048235b62f4` | 1821 |
| `solver/levels.txt` | `3f0cbf3fb079a3e0e62a1dfb410a0cae1be9721d8c21029feab344209150b9b8` | 10870 |
| `solver/profiles.json` (published as `.gz`) | `c1dcf29bfc13bd769bead5a097e8bc398f615578d49339c828ea692cd1777114` | 1005842 |
| `solver/results.json` | `829ccf397447e3fadb04a7d7315971e0d449506725f07e77702f09f1c5f3418c` | 3890 |
| `solver/solve.py` | `27d1bc3617f88e7b306dc2d8000bd8f61c2fbe2208899448b92a20c493959631` | 14351 |
| `solver/ver.py` | `128f3f59198e5481872971e5a167279879a7ee41d373b84c72f3f5d16c89ff82` | 137 |
| `audit/MANIFEST.md` | `3db676c30c789f0f5334fce0a8debb1ad1747ca1e575309326c472c4dfee3541` | 1555 |
| `audit/REPORT.md` | `b6fa45da020276a627b400da1dbd0cb7528bad7297edecf195b7c080afde00f2` | 11631 |
| `audit/compare.py` | `1db9fd341e7daaed5503fade21fe32a825bd1102eb94a93695439fd9c20979ce` | 2549 |
| `audit/profiles.json` (published as `.gz`) | `53e946e401910fe4d49d92ea731f009a24c0cec00b9f404aac4fc300291cf3ac` | 1019748 |
| `audit/results.json` | `936e429055ffba780235c07ecd7e044344f377584d921bb06d9179891ecd536a` | 4059 |
| `audit/solve.py` | `125f7db658e084180bdbd8adebbc8a1abe748b149a2e06c4f984bf8066964fdb` | 17996 |
| `audit/tails.py` | `2e8e443e200c5ac4c93ad869ddf7b4531bc58488f35a6a783a7481f788f7ccfa` | 720 |
| `solver_2/MANIFEST.md` | `fd055f904a163a5e41d56938b61581815e4fdadc70e7c7d6528d38e0e751cf94` | 2253 |
| `solver_2/REPORT.md` | `7e7ca8fdf18c346ff9e878e909a0c21af422a222c3545bf1c0ee2c4f2be9a64c` | 8638 |
| `solver_2/check_equations.py` | `d4a0e1b027e751e0d47ba8c119102219539fae9522f448b1724ede34f43fe665` | 2349 |
| `solver_2/check_guesses.py` | `9a9ef46c43e27b05a20fc3087a2a2b920a5871f5d489943d4b773d56e1e32a6b` | 1078 |
| `solver_2/diagnostics.json` | `17c0d0619ed0a1ae13ef65d1fe2a22ee0830d96171f9b1c8ba6252e9c4d80cb3` | 10269 |
| `solver_2/profiles.json` (published as `.gz`) | `7a3967bdbae57a59ce401ee5fd2cbf25e41a165b528162c953f9bd1c22210c8f` | 1106598 |
| `solver_2/results.json` | `1cecde8520f0dcf103e67faa5067acaa31b54ad1ae765434a0489666ebf857b4` | 3100 |
| `solver_2/solve.py` | `cbe3e3dc77dd19759bd959fbc3b07640ba6d2d53ec640f9b4500d413677df8a0` | 12368 |
| `solver_2/ver.py` | `c8f5a1fcb8bc81cd7411c26c542b9c8d0909c50caeecc518649bfa23a3c24b22` | 478 |

`solver/MANIFEST.md` above is the published, redacted copy. As the room returned it: `448917f23dfbdb233b82c24667413870abbb7eb870bd2d5df77c7fc1792bacc9`, 1910 bytes; the two differ in the one path. The three files handed to the audit room are the `solve.py`, `results.json` and `profiles.json` of `solver/`, checked by hash at the handoff.

The packet, checked by hash against the merged copy before each launch:

| File | SHA-256 |
| --- | --- |
| `packet/TASK.md` | `cc2b228947f6013003d8bacee5c61d6908d198aaa20ac66d243e1391fa9089f9` |
| `packet/TASK_AUDIT.md` | `ccded5d04b61973d0afad2c607574b300b4a52b88f98fa06a5782d054d0a6c38` |
| `packet/OPENING_PROMPT.md` | `95661eee4f73de9e810aa1ad829cb4f9ddf38c51fd01a24e9f5fbbd3f1dc22cd` |
| `packet/OPENING_PROMPT_AUDIT.md` | `d4ea55e1c9d883f3e5077eafefcaeb71aa56108982ea49202c5a15e6bf620f2e` |

The session transcripts stay out of version control:

| Transcript | SHA-256 |
| --- | --- |
| solver | `6ecb762b7ba76671842ed7751bf120aaf45df8d4c7e9d8f2d9e758b7e386a3b1` |
| audit | `c224fd399e9bb1e587661edcc18522e7514b25402cdbaebce2f400b82d9f0cdc` |
| second solver | `c33c008536d2739c4b9bbc29cd2c1abe7d8237a7893e4e3de1b83b5ac8e763ba` |

## 8. Declared before the comparison

| Point | Declared |
| --- | --- |
| The numbers compared | The solver room's, from `returns/solver/results.json`; the audit room's are shown beside them. The solver room's `K` is used as stated, with its step error |
| The author's fields and the tolerances | The G6 table of the task document's Amendment 2, unchanged |
| The transcription | Made by the maintainers from the author's files at commit `e627fb6`, after this page is merged. The comparison carries a mutation on each side, and both must turn it red |
| The outcome | Agree or disagree per output, both numbers shown. A disagreement is a result and goes to the author as a question. No `MODELS.md` cell moves on any outcome |
| The claim | A context-isolated independent-method reproduction (the standard's § 1), and no stronger one |
