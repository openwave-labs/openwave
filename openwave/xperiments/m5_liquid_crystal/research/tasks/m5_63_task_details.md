# M5.63: the crossing of two lines, planned again from a relaxed pair

> Opened 2026-11-30 from the author's answer on discussion #186 to the interim post of M5.62 ([discussioncomment-20036120](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20036120), 2026-11-30 20:17 UTC). Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md). The run it follows: part E of [M5.62](m5_62_task_details.md).

**Status: a stub.** No plan was written when this document was opened; nothing runs before a plan, its audit and the user's go.

## The ask (2026-11-30)

Part E of M5.62 did not run its crossing: two controls of the stepper were not met on the analytic seed, and the relaxed J line was found to be a structure of its own (a core with the eigenvalues of the K line's inside a ring where two eigenvalue branches exchange rank). The interim post asked the author three choices for a new plan, with a default for each; the author took the three defaults and added two things.

| Choice | The Author's Answer |
| --- | --- |
| The seed | "**Yes,** a pair relaxed at rest, with the stepper's controls repeated on that seed." |
| What a J line is | "**Yes,** cross the relaxed J structure with a K line and report it as such. Please also add one cheap static row first: break the axial symmetry with a small seeded tilt and see whether a piece leaves the axis." |
| The action | "**Yes,** M5.42 with L₁ = 0.03 and M5.47's time part." |
| Added: the resolution | "**Run at δ = 0.5,** or with a finer spacing at δ = 0.32, so that every core spans at least about two spacings" |

The author's reasons, in their words (evidence, not resolution). On the relaxed J line: "In Q₈, J = I·K, and a rank exchange is exactly where a class label changes meaning. Your reader's NOT RESOLVED is the honest word." On the action: the "no frame kinetic term" of capstone 5.0 "concerns isolated *charged* textures, whose energy grows with the box when the gaps are open. It does not forbid a small L₁ for neutral line crossings." On the resolution: on their lattice "a line's core costs nothing unless the lattice resolves it", and the core radii of part E at δ = 0.32 (0.34 for the K and J lines) "are below your spacing of 0.375", while the lines at δ = 0.5 "are resolved". On why the run matters: the complex four-line flag of capstone 5.0 "has no line defects", so "Your part E, on the real frame, is therefore the 2108-relevant line work."

## What a plan has to settle

1. The static row first: the size and the form of the seeded tilt, the box, and the words for "a piece leaves the axis" and "none does", with a control that can return each.
2. The relaxed pair: how two lines 6 apart are relaxed at rest without closing on each other, and what is held.
3. The stepper's controls on the relaxed seed, with bounds stated against that seed's own scales, fixed before the run; the faults of the plan of part E (E.7 on an analytic seed) as rules.
4. The resolution rule: every core at least about two spacings across, at δ = 0.5, and whether a row at δ = 0.32 on a finer spacing fits a box that holds the causal window.
5. The class reader on a field where two eigenvalue branches exchange rank: a control on such a field, or the words withheld there.
6. The registered sentence OW62-E1 ("Include a same-class pair as a control: it should reconnect.") and its scoring, carried over or restated by the author.

The readers, the seeds of single lines and the queue of part E ([`m5_62_e_reads.py`](../scripts/m5_62_e_reads.py), [`m5_62_e_seeds.py`](../scripts/m5_62_e_seeds.py), [`m5_62_e_run.py`](../scripts/m5_62_e_run.py)) are the starting code; the dynamics rows of that script ran only as smoke tests.
