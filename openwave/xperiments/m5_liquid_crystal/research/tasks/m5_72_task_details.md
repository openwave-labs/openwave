# M5.72: the six tests of the author's notices of 2026-12-12 and 2026-12-13

> Opened 2026-12-13 as one stub for six tests that the author offered in two notices on discussion #186 ([discussioncomment-20347924](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20347924), 2026-12-12 19:11 UTC, with capstone 6.2; [discussioncomment-20369468](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20369468), 2026-12-13 17:32 UTC, with the review and capstone 6.3). Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md).

**Status: a stub; behind the series [M5.71](m5_71_task_details.md) from 2026-12-13 until that series closed on 2026-12-18 ([released](#released-on-2026-12-18)).** The author's answer of 2026-12-13 put these tests after the question of the medium: "the six tests of my notices can come after." No plan was written when this document was opened, none of the six was sized, and nothing here is promised. When the task is taken up, each test is planned and sized against one go on its own, and a test that does not fit is filed among the rows open to contributors.

## The six tests, in the author's words

| # | Notice | Test | The Author's Words |
| --- | --- | --- | --- |
| 1 | 2026-12-12 | photon gate | "In the δ_vac = 0 vacuum (degenerate minor pair), is the pair's twist mode a linear massless mode with two polarizations, coupled to the degree current? If so, the independent Maxwell field is no longer needed." |
| 2 | 2026-12-12 | proton unwinding | "What is the energy of the saddle where the top gap closes at one point and the degree changes, and how does it scale with the top-gap stiffness? This compares directly with our Θ(H)." |
| 3 | 2026-12-12 | the missing g_A term | "What Berry phase does the degenerate minor pair pick up when transported around a charged core? This is the one native candidate left for the term linear in the rotation that g_A needs." |
| 4 | 2026-12-13 | rung parity | "Relax two loops of anticommuting classes, linked once and linked twice. Is a rung present only for the single link?" |
| 5 | 2026-12-13 | sextic floor | "With −c₆(∂d)⁶ on the top gap: what is the saddle action of a local gap closure, and does the B = 1 nucleon stay unchanged?" |
| 6 | 2026-12-13 | light | "In a two-quartet frame, do the two long-axis tilts propagate as two transverse modes, with a Gauss constraint and no mass?" |

## Three further tests (the author's notice of 2026-12-15 UTC)

Added on the notice of that day ([discussioncomment-20431430](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20431430); [thread record](m5_32_convo.md); evidence, not resolution), under the same terms as the six above: none was planned or sized when this section was written, and nothing here is promised.

| # | Notice | Test | The Author's Words |
| --- | --- | --- | --- |
| 7 | 2026-12-15 | doublet and Zeeman on one state | "For a relaxed charged hedgehog, compute the physical rotation generators and −∂H/∂B on the same two lowest states. Is there a −q r̂ term in the angular momentum?" |
| 8 | 2026-12-15 | clock branch exponent | "On your M5.71 turning branch, what is s in E ∝ J^s near the clock? s = ½ is what the electron's g requires." |
| 9 | 2026-12-15 | the 3/2 factor | "If you quantize a nucleon-like winding with the top axis pinned (planar orientation measure), do the axial and isovector moments rise together by about 3/2?" |

Test 8 is on the uniform turning branch that [M5.71.1](m5_71_1_task_details.md) reproduced, so it needs no new field run. Its plan has to state from which state the energy is counted, since the exponent depends on it, and that the branch is uniform while the model in which the review (version 3.0, Sec. 6) relates the exponent to the electron's moment is a twisting one. The author's clock paper (version 4.0, § 13; [citations](../../theory/_CITATIONS.md)) states the condition in words that fit this test: where the rate is set by the potential, $`\Omega = E / 2J`$ "is not a virial identity there but the condition that the static core supply an equal mass." A uniform branch has no static core.

## Test 8, read at the desk (2026-12-16 UTC)

The exponent was computed on the uniform clock branch that [M5.71.1](m5_71_1_task_details.md) reproduced, a few seconds of algebra with no plan and no word: a desk read, not a closed test. The chart (E1) with the textbook potential, the energy at fixed charge (E2), the clock branch followed from the static vacuum, and the energy counted from that vacuum, $`E_0 = V(1, 0)`$. Along the branch $`\Omega = dE / dJ`$, so

```math
s(J) = \frac{d \ln (E - E_0)}{d \ln J} = \frac{J \ \Omega}{E - E_0}
```

| Charge J | δ | Rate Over The Small-Charge Rate | s |
| --- | --- | --- | --- |
| 0.000001 | 0.000904 | 1.000000 | 1.000000 |
| 0.01 | 0.0904 | 0.99845 | 0.99922 |
| 0.1 | 0.2881 | 0.98387 | 0.99175 |
| 0.3 | 0.5088 | 0.94620 | 0.97094 |
| 0.5 | 0.6748 | 0.89648 | 0.93990 |
| 0.7 | 0.8375 | 0.81481 | 0.87884 |
| 0.7866, the last charge read below the fold at 0.78662 | 0.9581 | 0.69967 | 0.76830 |

So s = 1 near the static vacuum, falls along the branch, and stays above ¾ up to its end: on this branch, with the energy counted from the static vacuum, s = ½ does not occur. Two reasons, both algebra. Where the rate is fixed by a mass term the energy of the turn is $`J \Omega_c`$, linear in the charge; for a potential $`k \delta^{p}`$ along the split alone, $`s = 2p / (p + 2)`$, which is 1 for a mass term, 4/3 for a quartic, and ½ only for $`p = \tfrac{2}{3}`$. And a static energy $`E_s`$ added to the state lowers the exponent to $`J \Omega / (E - E_0 + E_s)`$, which is ½ when $`E_s = 2 J \Omega - (E - E_0)`$, at small charge the energy of the turn itself: the condition of the author's clock paper quoted above, that the static core supply an equal mass.

Script: [`m5_72_clock_exponent.py`](../scripts/m5_72_clock_exponent.py) (the identity above and a central difference of the logarithms, agreeing within $`2 \times 10^{-11}`$ at every charge); its output: [`m5_72_clock_exponent.json`](../data/m5_72_clock_exponent.json). Not computed: the review's twisting model, a state with a core, any number in M5's units.

The author agreed on 2026-12-16 ([discussioncomment-20462443](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20462443)): "the test belongs on a state with a core, not on the uniform branch; we will propose it later, not now." Test 8 waits for that proposal.

## What a plan has to settle first

1. **The action of each test.** The notices follow capstone 6.2 and 6.3, whose working action is not the action of the runs on OpenWave; each test names the action it runs on, and what a result on it does and does not say about the author's.
2. **Overlap with the record.** Tests 2 and 5 touch the gap-closing barrier of [M5.64](m5_64_task_details.md) and the protected barrier of [M5.66](m5_66_task_details.md); test 4 touches the crossing of [M5.65](m5_65_task_details.md). The plan states what the record already holds for each.
3. **The size.** Each test in the machine-free units of its instrument, against one go.

## Released on 2026-12-18

The series [M5.71](m5_71_task_details.md) closed on the author's answer of 2026-12-18 ([discussioncomment-20504117](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20504117); [thread record](m5_32_convo.md)), so the question of the medium no longer stood before these tests, and the roadmap row moved from BACKLOG to NEXT on the user's decision; the reply does not name the tests. None of the nine was planned or sized when this section was written, and test 8 waited for the author to propose it on a state with a core. Which tests come first, and where they stand against [M5.66](m5_66_task_details.md) and [M5.65](m5_65_task_details.md), was put on the list of questions for the next post from OpenWave.

## On hold in the backlog since 2026-12-25

With version 5.0 of the chain paper the author named three runs "that would help most, if they fit into M5" ([discussioncomment-20705895](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20705895); [thread record](m5_32_convo.md)). None of the nine tests of this page is among them. On the user's decision the roadmap row moved from NEXT to the head of BACKLOG that day, behind a later ask of the author; the three runs joined [M5.78](m5_78_task_details.md) and [M5.65](m5_65_task_details.md). Nothing else on this page changed.

## A tenth test (the author's notice of 2026-12-25 UTC)

Added on the notice of that day ([discussioncomment-20743900](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20743900); [thread record](m5_32_convo.md); evidence, not resolution), which lists it as the first of three runs "that would help most, if they fit into M5". It is recorded under the same terms as the nine above: it was not planned or sized when this section was written, and nothing here is promised. The two other runs of that list are in [M5.65](m5_65_task_details.md) and in part Q of [M5.78](m5_78_task_details.md).

| # | Notice | Test | The Author's Words |
| --- | --- | --- | --- |
| 10 | 2026-12-25 | the magnetic dipole of a steady clock | "A steady clock about the charge axis: is there a magnetic dipole? We find none, exactly. A run that shows one would prove us wrong." |

**What the paper says** (version 6.0; [citations](../../theory/_CITATIONS.md); the author's statements, not checked). Page 227: "a charge axis alone has no current in a steady state"; with one rate of twist the field strength is a gradient, so "currents run on singular lines only", and without a tail that makes the energy grow without end there is "no current, and no dipole. That holds for a ring and for a hedgehog with a clock." The post adds: "the tensor's own frame, turning steadily, has no magnetic dipole. So the electron's frame is not M's frame, and how the two are tied is open."

**What the record of OpenWave held on 2026-12-25.** The cell of the magnetic moment in [`MODELS.md`](../../../../../MODELS.md) is a negative for M5. The nearest reading on record is in [`m5_21_5_note.md`](../findings/m5_21_5_note.md), section 3: on the states and the functional of that series a clock that turns about the long axis gave no moment above $`10^{-3}`$ through the reading used there, while clocks about the two tilt axes gave moments that depend on the preparation. Q66 of the [question tracker](../m5_question_tracker.md) reads the remaining moment as the displacement term alone, the centered charge having no dipole. None of this is on the action of [M5.65, P1](m5_65_task_details.md#p1-the-action-the-names-and-the-reading-of-the-charge-axis). A plan for this test has to state the steady state it turns, how a magnetic field is read from M and its time derivative, and an input on which that reader returns a dipole; the paper's statement of page 227 names one exception of its own, a shell on which the axis melts, where "the current then runs on the shell".

On the roadmap the gate of this test is a plan of that kind; the nine tests above stay behind a later ask of the author, as the section before this one records.
