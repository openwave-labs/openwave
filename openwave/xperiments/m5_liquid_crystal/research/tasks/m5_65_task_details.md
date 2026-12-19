# M5.65: the crossing of two lines at δ = 0.4, from relaxed states

> Opened 2026-12-01 when [M5.63](m5_63_task_details.md) was closed at its static stage: the crossing that M5.63 planned as its stage X continues here, under the author's answers of 2026-12-01 on discussion #186 ([discussioncomment-20044536](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20044536), 05:35 UTC, and [discussioncomment-20057093](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20057093), 15:23 UTC). Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md). The runs it follows: part E of [M5.62](m5_62_task_details.md) and the static rows of M5.63.

**Status: a stub.** No plan was written when this document was opened; nothing runs before a plan, its audit and the user's go. The draft of the crossing inside M5.63 (its stage X, sections X.1 to X.15) was never frozen and never ran; it is superseded by the plan this task will write, and stays in that document as written.

## The ask

The ask is the one M5.63 opened with (the author's answer of 2026-11-30 to the interim post of M5.62, quoted there): a crossing of two lines of different class from "a pair relaxed at rest, with the stepper's controls repeated on that seed", on the action of M5.42 with $L_1 = 0.03$ and the time part of M5.47, with a same-class pair as a control and every core resolved. Two posts of 2026-12-01 fixed what M5.63 had left open (evidence, not resolution).

| Point | The Author's Words | What It Fixes |
| --- | --- | --- |
| The gaps | "For unequal gaps with resolved cores, δ = 0.4 is a compromise (gaps 0.6 and 0.4)." "Either is fine with us if the plan states the core radius in spacings." | the crossing runs at δ = 0.4, the choice recorded in M5.63 on 2026-12-01 |
| Which J to cross | "the split state, reported as such. It is lower, both tilt sizes reach it, and it is what we expected on 29 Nov" | the J/K rows start from the split state (an I line off the axis beside a K-like core) |
| A second row | "If it is cheap, keep the symmetric J crossing as a second row, labelled as a crossing from a state that is not the minimum." | an optional row from the untilted symmetric J structure, with that label |
| The core radius on a moving line | "contracted, as you propose, with both radii printed. Please gate on the contracted radius (at least about two spacings at γ = 1.25), so a speed that fails it drops out instead of being read." | the resolution rule reads the contracted core; a speed that fails it is not run or not read |
| OW62-E1 | "yes, at δ = 0.4 at each speed whose core stays resolved, with the equal-gap pair at δ = 0.5 printed beside." | the same-class pair is scored at δ = 0.4; the pair at δ = 0.5 is a print |

**The author's expectation, registered on 2026-12-01 and, in their words, "not yours to score":** "the K line passes or reconnects with the K piece (commuting classes), and its crossing with the I piece leaves a −1 tether, or two ½ lines of one class (I and K do not commute)." A plan quotes it beside the words of its rows and does not score it. The author restated it on 2026-12-01 at 20:34 UTC ([discussioncomment-20063697](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20063697)), naming this run "the M5.62 crossing": "Our registered expectation for the M5.62 crossing is unchanged: the K line passes or reconnects with the K piece, and the I piece leaves a −1 tether or two ½ lines of one class." Capstone 5.1 (Part I, Sec. I.0b), read that day, lists the crossing as the test of one of its routes to a protected proton in the 3×3 reading: "non-commuting lines cannot cross without a −1 tether".

## What the static rows of M5.63 hand over

All at δ = 0.4, half-width 12, read from the record of M5.63 (its sections S40.14 to S40.39); the end fields are local, with their regeneration commands in its section S40.23.

| Item | State On 2026-12-01 |
| --- | --- |
| The relaxed K lines and I lines | CONVERGED at spacings 0.3 and 0.25; $r_c$ 0.4926 and 0.4912 (K), 1.0199 and 1.0189 (I) |
| The untilted symmetric J structure | R-J40-030 CONVERGED, R-J40-025 LOOSE (gate 0.4 percent above the bar); K-like core $r_c$ 0.4831 and 0.4820, the band 3.21 to 4.47 |
| The split state | T-J40-030-a CONVERGED on a gate 0.6 percent under the bar: an I piece 5.01 to 5.10 from a K-like core 0.43 to 0.45 off the axis; the three other tilted rows LOOSE, with the same reads as prints |
| The resolution at rest | RES met at both spacings ($r_c / h$ 1.61 and 1.93 on the twin, 1.64 and 1.96 on the K line) |
| Whether the split state is lower | not read at δ = 0.4 under the frozen rule (LOOSE ends); printed: 10.6 and 10.7 percent below the twin at spacings 0.3 and 0.25 |
| The box | not read; printed: the piece 4.2, 5.0 and 6.3 from the core in half-boxes 9, 12 and 18, two of the three from LOOSE ends |

## What a plan has to settle

1. **An end rule for the static states.** In the runs of M5.63 of 2026-12-01, twelve of twenty-three relaxations (five of the twelve rows at δ = 0.4, five of the seven continued rows, two of the four box rows) stopped above the gate of $10^{-5}$ at stops where the optimizer no longer lowered $U$; on the rows at δ = 0.4 and the continued rows the restarts moved $U$ by at most $2.2 \times 10^{-11}$ of its value. A plan states, before its rows, what such a stop gives: a gate tied to the precision of $U$, another optimizer or precision, or a second test that a stopped end must pass; with a control that a state that is not an end fails it.
2. **The reading of the author's gate on the contracted radius.** The rule of M5.63 reads "every core spans at least about two spacings" as $r_c \ge h$, and for a moving line $r_c / (\gamma h) \ge 1$. At γ = 1.25 the K-like core of the twin then reads 1.29 spacings at spacing 0.3 and 1.54 at 0.25, and passes. Read as a contracted radius of two spacings it passes at neither spacing and asks a spacing of 0.19 or finer. The plan puts the two readings to the author with its default. Settled by the author's answer of 2026-12-02 (the section at the end of this document): the first reading.
3. **The start states of the pairs.** The split state is on record from one CONVERGED row at one spacing; the plan states how a pair with a split J is relaxed at rest at two spacings, in the box of the pairs, and which stored end it starts from; whether the symmetric J row is cheap enough to keep.
4. **The box.** The distance of the piece from the core followed the box in the prints of M5.63. The plan states the box of the pairs, what the piece's distance is in it, and what the crossing reads if the I piece and the K line meet before the cores do.
5. **The reader of the crossing on a split J.** The typed graph of the draft in M5.63 read a J structure with a ring; the split state has no ring and a second line. The words (PASS, RECONNECT, TETHER, BRIDGE and the rest) need their reachability shown in the geometry of the rows, for the K piece and for the I piece.
6. **The open findings of the fourth audit of the draft** (M5.63, the section on the author's answer on the gaps): a reconnection of two K lines whose corners still touch read BRIDGE; TETHER on a J/K row readable only at small separations; the critical path against the cap; the bound of one control of the stepper without a basis; a default start that the reachability checks never covered. Each is settled in the new geometry or shown not to arise there.
7. **The scoring of OW62-E1** by the table the author accepted on 2026-11-29, with the stricter reading printed beside it (the question EQ4 of the draft is withdrawn), at δ = 0.4, at each speed whose contracted core passes the gate.
8. **The stepper's controls on the relaxed seed**, the two that were not met on the analytic seed in part E of M5.62 among them.

## The author's answer of 2026-12-02: the gate is on the diameter, the box print reads as a pair pushed apart

The author answered the results post that closes M5.62 on 2026-12-02 at 06:55 UTC ([discussioncomment-20073321](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20073321); [thread record](m5_32_convo.md)). Two of its points bear on this task (evidence, not resolution), and its order puts [M5.64](m5_64_task_details.md) before it: "Order: M5.64 first."

| Point | The Author's Words | What It Fixes |
| --- | --- | --- |
| The gate on a moving core | "your default, the contracted radius of at least one spacing, both radii printed. My \"two spacings\" meant the diameter." | item 2 of the list above is settled: a speed is read while $r_c / (\gamma h) \ge 1$. On the twin's K-like core that holds up to $\gamma = r_c / h$ of 1.61 at spacing 0.3 and 1.93 at 0.25, and γ = 1.25 passes at both (1.29 and 1.54 spacings) |
| The print of the box | "As a print, the piece-to-core distance growing with the box (4.2, 5.0, 6.3 in half-boxes 9, 12, 18) reads like a pair pushed apart until the faces stop it, not a bound pair; we do not ask for more on it now." | no further box rows are asked. For items 3 and 4: on the author's reading the split state is two lines that repel, held at a distance the box sets, so the plan states the distance of the I piece from the K-like core as a property of the box of the pairs, not of the state, and says what a "J" row crosses when its two lines stand that far apart |

**After the record: the author's post of 2026-12-02 18:57 UTC.** In the answer to the plan post of [M5.64](m5_64_task_details.md) ([discussioncomment-20088379](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20088379); [thread record](m5_32_convo.md)) the author proposes a protected barrier "later (M5.65 or after)". It is filed as its own stub, [M5.66](m5_66_task_details.md); the scope of this task is unchanged.

## Held on 2026-12-13, behind the series M5.71

The author's answer of 2026-12-13 to the post on the medium under the field ([discussioncomment-20371335](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20371335); [thread record](m5_32_convo.md)) reads: "After M5.70, let your next runs go to the medium question. Hold the queued tasks meanwhile". This task was a queued task of that day. Its roadmap row moved from NEXT to BACKLOG, and it stays as written until the series [M5.71](m5_71_task_details.md) is reviewed or the author asks for it.

## Released on 2026-12-18

The series [M5.71](m5_71_task_details.md) closed on the author's answer of 2026-12-18 ([discussioncomment-20504117](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20504117); [thread record](m5_32_convo.md)): "The series stops, as its rule says, and the records stay." The reply does not name the held tasks: the reading made on OpenWave, on the user's decision, is that a hold given for the time of the series ended with it, and the roadmap row returned from BACKLOG to NEXT. Nothing else on this page changed: the task was a stub at that date, and its place among the released tasks was put on the list of questions for the next post from OpenWave.
