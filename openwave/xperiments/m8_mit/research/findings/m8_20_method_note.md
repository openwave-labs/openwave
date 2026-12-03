# M8.20 method note: the time arm's qualification on M8.16.1's instrument

Task: [`tasks/m8_20_task_details.md`](../tasks/m8_20_task_details.md), governing SHA-256 `ea42bab2dedcb522…`, pre-registered in [#748](https://github.com/openwave-labs/openwave/pull/748), amended in [#764](https://github.com/openwave-labs/openwave/pull/764) and updated in [#767](https://github.com/openwave-labs/openwave/pull/767); run from 2026-12-01T21:45:31Z to 2026-12-03T01:58:18Z on the folder pinned at MIT `5f7f45d7`, from a clone of MIT `main` at `f1eb1492`, under the maintainer's [go](https://github.com/openwave-labs/openwave/pull/767#issuecomment-7323430716), with its freeze block in [#768](https://github.com/openwave-labs/openwave/pull/768). The run stopped at its common gates.

**Scope**: one registered run of the time arm, the Strang splitting with the FFT cubic beside M8.16.1's pinned instrument, under M8.20's frozen driver, on one machine. It licenses the verdict as the record states it: the run stopped at a common gate, NOT QUALIFIED in every slot, at the arm of the broken pair, whose unmutated read of C3 at `ε = 2` and `N = 16` failed its admission at `h₀`. It does not license any member's frequencies, any comparison with Theorem 4.2 or Theorem 3.7, any convergence ratio, or a verdict on the time arm's dynamics.

## 1. Equations first

### 1.1 The read

At a member's point, `k` directions each run as a `±δ` pair under the time arm. Their half differences, taken to the carrier's rotating frame at its measured rotation and projected off its generalized kernel, are observed every `h₀` of time, and the one-step map is fitted to them by least squares at the data's numerical rank. Its eigenvalues `μ` give `λ = log(μ)/h₀` (§ THE READ, steps 2 to 6). Where prescribed, the ladder repeats the read at `h₀/8`, `h₀/16` and `h₀/32`.

### 1.2 The admission

Each fitted eigenvalue is matched to the member's stored groups, whose tolerance is `b_g = 10⁻³ |L_g|`, with `L_g` Theorem 4.2's leading order at the point (§ THE REFERENCES AND THE TOLERANCE). The admission asks the eigenvalues matched to a group for its pairs or quartets. Under the first of the five readings [#767's approval](https://github.com/openwave-labs/openwave/pull/767#pullrequestreview-6138656213) admits, an eigenvalue is classed by its axis at a tenth of `b_g`, so a real group's eigenvalues lie within `0.1 b_g` of the real axis. A failed admission, of rank or of match, is an outcome of its own (§ THE VERDICT, STOPPING AND OUTCOMES).

### 1.3 The arms and the common gates

The common gates are controls 1 and 2, every control and read on the rigid families in `R1` and `R3`, and the arms of the registered run, whose unmutated reads are scored with their slots. Each arm must fail its named check at `h₀`; the broken pair, on C3 at `ε = 2` and `N = 16`, leaves the `−δ` run out, and its named check is that "its admission fails, or some group lies outside `b_g + 2|e_g(h₀)|` of its stored value", with `e_g(h₀)` the unmutated read's error (§ MUTATION ARMS). A check its arm leaves green is not discriminating, and the run stops as at a common gate: NOT QUALIFIED in every slot.

## 2. Equation-to-code map

All at MIT [`5f7f45d7`](https://github.com/dmobius3/mode-identity-theory/tree/5f7f45d7b9f0afd25927026ed3abcb702ab74a58/files/tools/files/openwave/files/m8-20), the folder the go names.

| Equation | Code |
| --- | --- |
| the fit and `λ = log(μ)/h₀` | [`readcore.Fit`](https://github.com/dmobius3/mode-identity-theory/blob/5f7f45d7b9f0afd25927026ed3abcb702ab74a58/files/tools/files/openwave/files/m8-20/readcore.py#L19-L44), through [`member.read`](https://github.com/dmobius3/mode-identity-theory/blob/5f7f45d7b9f0afd25927026ed3abcb702ab74a58/files/tools/files/openwave/files/m8-20/member.py#L260-L265) |
| `b_g = 10⁻³ \|L_g\|` | [`readcore.tolerance`](https://github.com/dmobius3/mode-identity-theory/blob/5f7f45d7b9f0afd25927026ed3abcb702ab74a58/files/tools/files/openwave/files/m8-20/readcore.py#L176-L178), with `L_g` from [`loader.reference`](https://github.com/dmobius3/mode-identity-theory/blob/5f7f45d7b9f0afd25927026ed3abcb702ab74a58/files/tools/files/openwave/files/m8-20/loader.py#L152-L174) |
| the admission, and the axis class at a tenth of `b_g` | [`readcore.admit`](https://github.com/dmobius3/mode-identity-theory/blob/5f7f45d7b9f0afd25927026ed3abcb702ab74a58/files/tools/files/openwave/files/m8-20/readcore.py#L56-L90) and [`readcore.pairs`](https://github.com/dmobius3/mode-identity-theory/blob/5f7f45d7b9f0afd25927026ed3abcb702ab74a58/files/tools/files/openwave/files/m8-20/readcore.py#L93-L132), the line at [`score.FLOOR_TENTH`](https://github.com/dmobius3/mode-identity-theory/blob/5f7f45d7b9f0afd25927026ed3abcb702ab74a58/files/tools/files/openwave/files/m8-20/score.py#L55) times `b_g` |
| the arm judged at `h₀` on its unmutated read | [`driver.arm_judgment`](https://github.com/dmobius3/mode-identity-theory/blob/5f7f45d7b9f0afd25927026ed3abcb702ab74a58/files/tools/files/openwave/files/m8-20/driver.py#L580-L597) |
| the stops and the verdict | [`score.stops`](https://github.com/dmobius3/mode-identity-theory/blob/5f7f45d7b9f0afd25927026ed3abcb702ab74a58/files/tools/files/openwave/files/m8-20/score.py#L294-L301), [`score.verdict`](https://github.com/dmobius3/mode-identity-theory/blob/5f7f45d7b9f0afd25927026ed3abcb702ab74a58/files/tools/files/openwave/files/m8-20/score.py#L304-L331) |

## 3. The run

- **The environment.** CPython 3.13.13, NumPy 2.5.0 and SciPy 1.18.0 under macOS 15.8.2 on arm64, as `FROZEN.json` records it, read again after the run with no difference.
- **The order of the freeze.** The go at 2026-12-01T19:47:16Z; `FROZEN.json` written at 2026-12-01T19:58:15Z, pin `bb406f8ed1d6e821…`; #768 opened at 2026-12-01T20:07:36Z and merged at 2026-12-01T20:45:08Z, its block `4e9e9a831603a4e6…`.
- **The launch.** One launch, `driver.py --block` with the published block's SHA-256 and four jobs, from a clone of its own at MIT `f1eb1492`, on mains power with sleep held off. The driver's checks of the freeze passed before it wrote its schedule.
- **The run.** Its log opened at 2026-12-01T21:45:31Z at the manifest `e110ac2c17a36d2b…` and the block above, and the run stopped at 2026-12-03T01:58:18Z: 25 tasks completed, at most four at once and each on one thread, no interruption and no resume. Its 38 logged outputs match their logged SHA-256.
- **Deviations.** None in the run.

## 4. Results against the frozen terms

[`RECORD.md`](https://github.com/dmobius3/mode-identity-theory/blob/9ad1ccc1764134c504c53d9b8ace7a43a1694af2/files/tools/files/openwave/files/m8-20/record/RECORD.md) gives the run, the failing check and point, everything else the run did, the outcomes kept apart, a reading after the run, and the files.

- **The verdict:** The run stopped at a common gate. NOT QUALIFIED in R1 (arm: the broken pair, C3 eps=2 N=16); R2 (arm: the broken pair, C3 eps=2 N=16); R3 (arm: the broken pair, C3 eps=2 N=16); R4 (arm: the broken pair, C3 eps=2 N=16); R5 (arm: the broken pair, C3 eps=2 N=16).
- **The failing check and point.** C3's unmutated read at `ε = 2`, `N = 16`, in `R4`: step 1 held to the stored record; three directions; six runs at `h₀` = 0.05814, control 1 and control 7 at round-off; and its admission at `h₀` refused it, "match: stored group 0, real of size 3: an eigenvalue 2.64e-06 off the real axis, beyond a tenth of b_g". The group is a real triple at 0.019187, `b_g` = 1.988e-05, so the eigenvalue lay 0.133 `b_g` off the real axis, against the line at 0.1 `b_g`. The read admitted no step, so the arm was returned not red with its mutated fit not evaluated, and its item failed: a common gate.
- **Logged and adjudicated.** Common controls 1 and 2 passed; the broken pair's item failed.
- **Logged but not fully adjudicated.** 23 of control 5's 24 continuum tasks completed, `R3` at `N = 24` on the finest step still running at the stop, and no control 5 item was written; at C3's read, step 1 and controls 1 and 7 at the member returned passing items, deferred to `R4`, which the stop left unscored.
- **Begun but not completed, not logged and not in the verdict.** In `R1` and `R3`, controls 3, 4, 7 and 8 had passed and control 9 had begun; on the rigid families at `N = 16`, control 5 had passed and control 6 had begun, the console reporting a passing subcheck in `R1` but no completed record of control 6.
- **Not started.** The rest of the common gates: control 9 on the rigid families at `N = 16`, their whole context at `N = 24`, and the arms of the kick and the flipped Krein form; and every slot, `R2`, `R4` and `R5`, with its controls and its members' reads, C3's aside.
- **Outcomes, kept apart:** one failed admission, of match, at C3, `ε = 2`, `N = 16`, at `h₀`. No failed value, no Unresolved group, no run past `C̄`, and no point without an eligible ratio, since no read reached them.

## 5. Findings after the run

The readings in this section rest on the record and the frozen code. They are not further tests, score nothing and move no verdict.

### 5.1 The axis line at `h₀`

The fitted map at `h₀` placed an eigenvalue of C3's real triple 2.64 × 10⁻⁶ off the real axis, the largest distance the admission found, about 1.4 × 10⁻⁴ of the group's value and 0.133 `b_g`. On the synthetic systems of the qualification's test 2, the same triple split at most 1.9 × 10⁻⁴ `b_g` off the axis; the registered read split it about 700 times as far. Whether the split decreases under step refinement, as a time-discretization contribution might, is OPEN: the read stopped at `h₀` and supplies no finer-step comparison.

### 5.2 How one read's refusal stopped the run

`driver.arm_judgment` judges the broken pair on its unmutated read's fit at `h₀`; where that read admits no step, it returns the arm not red, and the mutated fit is not evaluated (DERIVED from the frozen code and the pinned plan). The pinned `DRIVER_PLAN.md`, item 6, states the rule: "An arm whose unmutated read did not complete at `h₀` fails its item." The terms' § MUTATION ARMS names the broken pair's check, "its admission fails, or some group lies outside `b_g + 2|e_g(h₀)|` of its stored value", whose second clause rests on `e_g(h₀)`, the unmutated read's error, which a read refused at `h₀` does not give; it does not name the case of an unmutated read that fails its own admission, and the five readings put to the maintainer in #767 do not include it. Under the code's reading the arm cannot discriminate, and the run stops. Under another possible reading, C3's failed admission belongs to `R4`, while the arm stays unevaluated because its baseline did not admit; whether the arm may then be judged on its own admission, and what would show discrimination when the baseline also fails, the terms do not settle. The maintainers' adjudication is sought on that disposition. Under either reading the failure stands as registered: nothing is rerun, and a ratified defect of frozen text is recorded and does not by itself open a second qualification (§ THE VERDICT, STOPPING AND OUTCOMES).

## 6. Provenance

- **Terms:** `tasks/m8_20_task_details.md` at OpenWave `53c3a48a`, SHA-256 `ea42bab2dedcb522…`.
- **Code:** MIT `5f7f45d7`, the folder the go names, its manifest at `e110ac2c17a36d2b…` over 150 files.
- **Freeze:** `FROZEN.json`, pin `bb406f8ed1d6e821…`, carried in full by [the freeze block](../m8_20/freeze_block.md).
- **Record:** MIT [`9ad1ccc1764134c504c53d9b8ace7a43a1694af2`](https://github.com/dmobius3/mode-identity-theory/tree/9ad1ccc1764134c504c53d9b8ace7a43a1694af2/files/tools/files/openwave/files/m8-20/record). It holds `RECORD.md`, the run's outputs as the driver wrote them, its log with every output's SHA-256, and the partial outputs of the two contexts the stop cut short, marked so.

## 7. What this run does not verify

- **The time arm's dynamics.** No completed, scored member comparison with Theorem 4.2 or rigid-family control 6 comparison with Theorem 3.7 entered the verdict.
- **Any slot.** `R2`, `R4` and `R5` were not scored; their controls and their members' reads, C3's aside, did not run.
- **The kick and the flipped Krein form.** Neither arm ran.
- **Whether C3's split shrinks with the step.** The read stopped at `h₀`.
- **Other machines.** The run is on one machine, and bitwise agreement is not claimed.
- **The platform's criteria.** No `MODELS.md` cell moves, and M8.7's gate is unchanged.

## 8. Audit record

Before filing, the record and this note were checked against the frozen terms, the frozen code and the run's files: the 38 logged outputs at their logged SHA-256, the 46 files of the record byte for byte the clone's; the verdict, the gate record and the stop read from their files; the failing admission's `b_g` and ratio recomputed from the frozen references; and the code's path to the stop read in `readcore.pairs` and `driver.arm_judgment`. No member was read again after the run, and nothing was rerun.
