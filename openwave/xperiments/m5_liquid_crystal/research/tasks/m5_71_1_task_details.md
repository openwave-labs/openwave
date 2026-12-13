# M5.71.1: the review's computed results, reproduced on OpenWave

> Opened 2026-12-13 as the first task of the series [M5.71](m5_71_task_details.md) (the medium under the field), on the author's answer of that day: "The reproduction first, as you propose." Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md). The document reproduced: the author's review "Superfluid liquid crystals", version 1.0 of 2026-12-13 ([`_CITATIONS.md`](../../theory/_CITATIONS.md); Zenodo record 25161158, the file's md5 `18ac346ed40adb0ee92d383c52d9a620`).

**Status: a stub.** No plan was written when this document was opened; nothing runs before a plan, its audit and the user's go. Desk work: scripts of seconds to minutes, no long run.

## The task

The review grades its statements as exact, computed, hypothesis or open. This task rebuilds a fixed list of its computed statements on OpenWave, with code written on OpenWave from the review's text alone, and with controls that can fail. None of the author's code is run, and the review's sources archive is not opened. A statement that is reproduced counts as checked on OpenWave from then on; until then it is text.

## Candidates for the list

Read from the review's text on 2026-12-13 (evidence, not resolution). The plan fixes the list, gives each number's place in the review, and states what the text leaves open.

| # | Statement In The Review | Its Numbers There | Place |
| --- | --- | --- | --- |
| 1 | the law of the turning vacuum: at a fixed twist charge $`J`$ the minor split opens as $`\delta = \sqrt{J / 2 \Omega_c}`$ and the rate is $`\Omega_c = \sqrt{V_{\delta\delta} / 2}`$, to leading order in $`J`$ | on the textbook potential ($`A = -1`$, $`B = C = 1`$), direct minimization within 0.4 percent for $`10^{-12} \le J \le 10^{-3}`$, the rate within 0.7 percent of $`\Omega_c`$ | Sec. 6, Eq. (1) |
| 2 | the clock branch is metastable: a tumbling rotor branch lies below it at every $`J`$ | an energy of about $`J^2 / 9`$ against $`\Omega_c J`$; a barrier of 0.177 at small $`J`$ in the uniform chart | Sec. 6 |
| 3 | the effective quartic of the minor split, with the long-axis order relaxed, is negative on the textbook potential | $`\kappa = -17/240`$ (computed there as −0.0709), against $`+1/16`$ with the order frozen | Sec. 6 |
| 4 | every quartic potential of the spatial block leaves the minor pair degenerate, so a static vacuum with a zero minor split is the generic case: at a stationary point of a potential of degree at most four in the eigenvalues, at most three eigenvalues are distinct, and below degree eight no symmetric polynomial has a strict minimum with four distinct eigenvalues at fixed trace (both graded exact in the review) | the computed part: a stationary point of a bounded quartic with three distinct eigenvalues, one of them double, is a saddle; for a pair in the middle of the spectrum this rests on a count (no minimum among 9,000 local minima of 1,500 random bounded quartics), with a written proof marked open | Sec. 5 |
| 5 | the shape of the entities sets the minor stiffness and the sign of the relaxed quartic | the stiffness falls to zero at a critical shape of 0.297, 0.314 and 0.320 at three temperatures; the quartic changes sign near 0.23; the anchor $`k_B T_{NI} = 0.22019 \ U`$ in the $`P_2`$ normalization (0.146796 $`U`$ in the review's own) | Sec. 7 |

## What a plan has to settle

1. **The list**, and for each item the exact definition the review uses (the chart of $`Q`$, the normalization of $`\delta`$ and $`J`$, the potential's constants). Where the text does not fix a definition, the plan says so and takes the reading it states, with the other reading printed.
2. **Words fixed before the result**, per item: reproduced within the review's own stated tolerance; differs, with the number; or not reproducible from the text, with what is missing.
3. **Controls that can fail**, each with its failing input: a known closed form that the minimizer must return, a second code path for every number, and for item 4 a potential constructed to have a split minimum, which the counter must find.
4. **What the review's $`\delta`$ is in M5's terms.** The review's split is defined on the traceless order tensor; M5's working vacuum is $`D = \mathrm{diag}(g, 1, \delta, 0)`$. The plan states the map between the two, or states that the review does not fix it; [M5.71.2](m5_71_2_task_details.md) reads the same map.
5. **The version.** The review is pinned at version 1.0. A later version is not read into this task; a difference found later is recorded as a dated note.

## What the result could show, under the series' test of value

A reproduction fixes no number of the field level by itself. It decides whether the statements the later tasks of the series build on (the law of item 1 above all) hold as written, on code independent of the author's.
