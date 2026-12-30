# M12.2 maintainer review: the step recomputed with a separate implementation, and the task closed

> Task: [M12.2](../tasks/m12_2_task_details.md). The author's record is the [method note](m12_2_method_note.md), with the [second audit](m12_2_second_audit.md) and the [disclosure](m12_2_disclosure.md). This note is the maintainers' side: the eleven-stage step written again by an AI agent, every stored state of the author's record set beside it, the readouts and the verdict recomputed from the stored arrays, and the author's reader run. It was written at the merge of [#864](https://github.com/openwave-labs/openwave/pull/864) on 2026-12-30.
>
> **Verdict.** Every number of the author's record that we recomputed agrees, to roundoff. The registered verdict stands as reported: C4 PASS, C5 PASS, aggregate PASS. The task is closed. No `MODELS.md` cell moves.
>
> **Scope**: the prescribed split step on the periodic unit grids 4 x 5 x 6 and 5 x 6 x 7, through T = 0.15 at 6, 12 and 24 steps. It licenses "the FFT solver, the Taylor reference and an implementation written for this review agree on that step to an absolute `9e-15` at every stored time, and the seven injected faults are seen". It does not license a statement on continuous time, on other grids or longer times, on an error that all these implementations share, on binding, on a vacuum wave or on any row of the scorecard.

## 1. What was recomputed, and how

An AI agent working for the maintainers wrote [`m12_2_maintainer_recompute.py`](../scripts/m12_2_maintainer_recompute.py) from the equations of the task page. Each axis stage is advanced by diagonalizing every cyclic line matrix, and the integrated current is taken analytically from that decomposition. It uses no FFT and no Taylor series, and it imports nothing of the author's. The recorded output is [`m12_2_maintainer_recompute.json`](../data/m12_2_maintainer_recompute.json).

Three limits on "separate". The column order of the input table and the layout of the stored arrays are the author's storage format. The maintainers had read the pinned solver and the Taylor reference for the review of [#861](https://github.com/openwave-labs/openwave/pull/861); the implementation here shares no code with them. And it is the same kind of method as the author's diagonalization audit, in separate code, with the current taken analytically where that audit uses a quadrature.

| Step | Result |
| --- | --- |
| The four inputs rebuilt from the recipe of § 3 of the task page | The digests of D4, D5, C4 and C5 equal the page's, and the integer Gauss identity holds at every site |
| Our map run on the rehearsal cases D4 and D5 first, to arm it, before we ran it on C4 or C5. Both runs came after the results were submitted. In the review of #861 the first P had been applied to C4 and C5, as disclosed there | Gauss, norm, single-step return and gauge covariance hold to `1.2e-14` or better; the three refinement ratios are 4.001 to 4.005; the first impulse of the BS fault misses by 0.02694, in line with the "more than 0.0269" of the task page for D4 |
| Our map run on C4 and C5, after the results were submitted, and set beside the author's stored summary | Initial energy and norm are identical; the seven activity values agree to a relative `1.3e-16`, the three energy errors to a relative `4.6e-10` or better, the two state differences to `3.3e-12`, and the eight fault sizes to `8.1e-14` |

## 2. The stored arrays against our map

The author's 32 array files were read as data from the [results folder](https://github.com/fiedorowiczsz-eng/torus-physics/tree/82168197286da0a1f4623cf31c9b045d98e5d1d8/openwave/m12_2/results) at the pinned commit. The table gives the largest absolute difference, in the distance of § 5 of the task page, between a stored state and our map started from our decoded inputs. Every stored start and every trace entry, in all 32 files, equals those inputs exactly.

| Stored | C4 | C5 |
| --- | ---: | ---: |
| Candidate histories, three levels | `7.83e-15` | `8.65e-15` |
| Reference histories, degree 12 | `8.42e-15` | `6.82e-15` |
| Reference histories, degree 16 | `8.42e-15` | `6.82e-15` |
| Gauge-transformed candidate histories | `7.96e-15` | `7.11e-15` |
| Single-step returns, against our reverse step applied to the stored first state | `1.71e-15` | `1.50e-15` |
| Candidate first-step traces, 12 snapshots a level | `1.59e-15` | `1.46e-15` |
| Reference first-step traces | `1.65e-15` | `1.49e-15` |
| Reference force after the first P | `4.44e-16` | `8.88e-16` |
| Reference integrated currents, six visits a level | `6.94e-18` | `6.94e-18` |
| The seven faulted steps, 12 snapshots each, against our map with the same fault | `1.59e-15` | `1.46e-15` |

The last row covers all seven faults, the compensating one included. The endpoint of BS is the clean endpoint to `6e-17`, so an endpoint says nothing about it. Between its two B stages the electric field of BS stands 0.029 (C4) and 0.026 (C5) away from the clean step, and our map with the same fault follows the stored snapshots there.

## 3. The readouts and the verdict, from the stored arrays

The readouts of § 5 and § 6 were recomputed from the stored arrays with the functions of our script. The table gives the largest value over the three levels.

| Readout | C4 | C5 | Limit |
| --- | ---: | ---: | ---: |
| First step | `3.143e-16` | `4.450e-16` | below `3e-12` |
| Eleven first-step stages | `3.143e-16` | `4.518e-16` | below `3e-12` |
| Each B increment against the reference impulse | `1.4e-17` | `1.4e-17` | below `3e-12` |
| Entire trajectory | `3.420e-15` | `4.345e-15` | below `3e-11` |
| Return | `7.076e-16` | `8.252e-16` | below `3e-12` |
| Gauge | `2.665e-15` | `2.665e-15` | below `2e-11` |
| Gauss | `4.538e-15` | `5.294e-15` | below `2e-11` |
| Matter norm | `6.217e-15` | `1.321e-14` | below `1e-11` |
| Refinement ratios, three a case | 4.0013 to 4.0052 | 4.0013 to 4.0051 | 3.5 to 4.5, inclusive |

- **Against the author's stored summary.** Of its 76 numbers a case (64 measured values and 12 snapshot counts), 71 on C4 and 70 on C5 come out identical bit for bit. The others differ by `4.5e-16` or less: three B increment errors a case, the signed residual of the B fault, and three entries that the second audit also reconciles: reference norm on C4 and reference Gauss on C5 by the order of summation, the force minimum on C5 by the route of the differences.
- **The verdict.** Our reading of the rules of § 7, applied to these readouts, gives PASS for C4, PASS for C5 and PASS for the pair, with no missed limit, no failed witness and no unresolved ratio. The three ratio decisions of the reference are the candidate's. The reading also asks for six record checks: finite arrays, the types and shapes of the field arrays, the labels of every file (case, step size, step indices, degree, fault name), the stage order of every traced file, every stored start and trace entry equal to the decoded inputs, and the copies of the electric field around each B stage equal to the trace. Each of the six was seen to fail on an altered copy. It asks as well for the 22 receipts of the author's stored summary. Those receipts are the author's record of the reader's demonstrations and record checks: they were read as stored and enter as given.
- **Our reader can fail.** Ten single edits of copies of the stored arrays (an electric link at three times, the degree 16 reference, a return, a gauged state, a gauged start, the matter norm, one B copy, one stage snapshot) each moved the named readout across its limit. No edit was made to a faulted array, and none tests a fault gap, an activity floor, a refinement ratio or the unresolved branch.

## 4. The author's reader and record

| Check | Result |
| --- | --- |
| The checksum list of the results folder | Its digest is the one the method note prints (`8ea84a20…bc816`), and all 250 listed files match |
| The digests pinned in the reader | Handoff, analysis manifest and source inventory match; the 34 raw assets and the 29 analysis assets match their manifests; the staged solver has the digest of the task page |
| [`m12_2_reproduce.py`](../scripts/m12_2_reproduce.py) at `83aae839`, read in full and run once in a sandbox with the network denied | Exit 0, and its output equals the expected headline file of the record |
| The same reader on five altered copies of the record | Each stops at a digest, file or commit check: one changed byte in an array file, a changed summary file, a missing file, another commit id, a changed verdict file. Its comparison of recomputed with stored values is not reached by these copies |
| Its decision function on 22 altered copies of the stored C4 summary | 20 return the word the task page gives, one stops on a missing entry, and one departs (note 2 below) |
| The access log, read as data | One collection (17:15:43 to 17:15:52 UTC) and one assessment (17:16:02 to 17:16:12 UTC), with the handoff digest anchored between the two. GitHub records the merge of the registration at 17:10 UTC |
| The author's account of the maintainers' check before the merge | It restates § 2 of the [review of #861](https://github.com/openwave-labs/openwave/pull/861#pullrequestreview-6562944753) accurately |

The sandbox run used CPython 3.12.14 and NumPy 2.5.3, which is not the stack of § 4 of the task page.

## 5. Notes

1. **The two reference degrees cannot differ here.** Degrees 12 and 16 are byte-identical at every saved time, as the author reports, and our reading gives a gap of exactly zero: at the coarsest step the task page bounds the terms past degree 12 by `2.5e-31` in operator norm. The degree comparison of § 5.1 therefore cannot show an error that both degrees share. What speaks for the reference is that separately written implementations agree with it: the FFT candidate, which is a different method and the object under test; the author's diagonalization audit and our map, which are the same kind of method in separate code; and the local Padé and Newton-Cotes checks that the second audit reports. An error common to all of them would not be seen.
2. **The offline reader.** It compares its recomputed values with the stored ones by exact equality, which held on a second stack here and need not hold on every one. In its decision function, one of the nine limit entries that is not a number reads FAIL, where § 7 says INVALID. Neither acts on this record.
3. **The standalone scalar checker of the registration.** The second audit found that an overflowing quotient would read FAIL there where § 7 says INVALID, while the full measurement path stops with an error. No measured quotient is near it: the smallest denominator is more than 700,000 times the floor.
4. **Where the evidence lives.** The registration commit `34e981366ec986c23cc4b737028957258147e8a0` and the results commit `82168197286da0a1f4623cf31c9b045d98e5d1d8` sit on side branches of the author's repository, each under a tag. The digest of the checksum list is `8ea84a205c63c0b3b2fda8ff3daa9a6e9c96aaf2f721080fef51e9bdbf2bc816`, so a later copy can be checked against it.

## 6. Not checked

| Not Checked | What Stands In Its Place |
| --- | --- |
| The author's programs other than the offline reader were not run, and were not read in full for this review | The stored arrays of the solver and the reference were compared with our map, and the registered reader's stored summary with our readouts |
| The figures of the diagonalization audit (validation receipt, file table), the results of the custody checkers, the 15 source diffs of the traced and faulted copies, and the figures of the method note outside the 76 numbers of the stored summary (the endpoint table, the contraction ratios, the counts of edits, challenges, checks and mutations) | Taken as reported. The stored snapshots of the faulted steps were compared with our map |
| The demonstrations behind the 22 receipts | The receipts were read as stored; ten edits were made on our reader |
| That the logged run was the only one | Nothing can show it from a record, as the second audit says |
| The 18 dispositions of the second audit | Not derived again; its three reconciled entries are the three seen in section 3 |
| The interpreter and library versions of § 4 of the task page | The comparison is of stored arrays, and our map agrees with them on another stack |

## 7. Reproduce

From the repository root, with NumPy installed. The first command needs nothing of the author's. The second needs the results folder at the pinned commit, fetched as the [method note](m12_2_method_note.md#reproduce-the-headline-numbers) describes. Both take a few seconds on one core.

```sh
python3 openwave/xperiments/m12_torphy/research/scripts/m12_2_maintainer_recompute.py --out own.json
python3 openwave/xperiments/m12_torphy/research/scripts/m12_2_maintainer_recompute.py \
    --record ../m12-evidence/openwave/m12_2/results/work/m12-primary --out record.json
```

The recorded output holds the figures of sections 1 to 3. The checksum checks and the sandbox runs of section 4, and the altered copies that arm the six record checks, were made with scratch scripts that are not in the repository.

The checks of this note were run by an AI agent working for the maintainers, and its text was drafted with that assistance. An independent agent then tried to refute it, and its findings are folded in.
