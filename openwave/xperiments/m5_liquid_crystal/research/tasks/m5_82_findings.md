# M5.82, findings: the registered run of a charge axis with a connection of its own, seven rows

## 1. What this is

> The record of [M5.82](m5_82_task_details.md) under its plan as merged ([#867](https://github.com/openwave-labs/openwave/pull/867), commit `c904e9c`), run once with the files pinned in its § 3 and with the integer 3372542408, which the maintainers took from the hash of the merge. Runs and page are the author's, made with AI assistants. Raw files: [`m5_82_outputs/`](../data/m5_82_outputs/), with their digests in [`m5_82_receipt.json`](../data/m5_82_receipt.json). Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md).

**In one paragraph.** Part A: 70 of 70 lines inside their bars, 8 of 8 groups MET. Part B: 34 of 34 lines inside, 7 of 7 rows RETURNED.

**What the plan asks the author to state (§ 4).** Both parts were run after the merge, with the files as pinned in § 3, into empty folders. The digests were compared before the first and after the last run: 11 of 11 as printed there. No file was changed, no run was stopped or repeated, and no output is left out.

**The machine.** AMD Ryzen 9 5950X 16-Core Processor, 32 threads seen, Linux 6.8.0-149-generic in a virtual machine. gcc (Ubuntu 11.4.0-1ubuntu1~22.04.5) 11.4.0. Python 3.10.12, NumPy and SciPy 2.2.6 1.15.3.

**The controls.** `check17.py`: 10 passed, 0 failed. `mutate17.py programs`: 34 of 34 spoiled places caught; 0 kinds of lines never OUT. `mutate17.py reader` on the records of this run: 70 lines, 0 never fail; records that are not whole: 809 of 809 noticed. The last table of `mutate17.py programs`, which the review asked for, is in § 6.

## 2. The words

| Row | Part A | Part B | Asked, by § 7 of the plan |
| --- | --- | --- | --- |
| Charge quantization | MET | RETURNED | ✅ |
| Electric force | MET | RETURNED | ✅ |
| Lorentz covariance | MET | RETURNED | ✅ |
| Spin-½ statistics | MET | RETURNED | the maintainers' decision: does this class meet the sentence? |
| EM waves | MET | RETURNED | ⚠️, since the square of the curvature is declared |
| Particle stability | MET | RETURNED | ✅ kept, with this action as a second evidence base |
| Antimatter + annihilation | MET | RETURNED | ✅ kept, with this action as a second evidence base |

The marks are the maintainers' to decide. The class of a full turn is read on relaxed charges with the frame held at the faces of the box; whether that is the sign the row asks for is their decision too.

## 3. Part A, line by line

70 of 70 lines. The bars were chosen knowing the outcome of earlier runs (§ 9 of the plan), so this part is a reproduction. "Share" is the largest distance from the wanted value over the bar.

| Row | Line | Read | Wanted | Bar | Share |
| --- | --- | --- | --- | --- | --- |
| Charge quantization | held as a ring of 3 a, energy over 2 pi T a + 4 pi^2 c4/a, three runs | 1.0107 1.0107 1.009 | 1 | ± 0.015 | 71 % |
| Charge quantization | the same, box of 16 a over box of 20 a | 0.99999 | 1 | ± 0.005 | 0 % |
| Charge quantization | the same, spacing 0.5 a over 0.4 a | 1.0017 | 1 | ± 0.01 | 17 % |
| Charge quantization | held as a ring of 5 a, energy over 2 pi T a + 4 pi^2 c4/a, three runs | 1.0112 1.0113 1.0088 | 1 | ± 0.015 | 75 % |
| Charge quantization | the same, box of 16 a over box of 20 a | 0.99996 | 1 | ± 0.005 | 1 % |
| Charge quantization | the same, spacing 0.5 a over 0.4 a | 1.0024 | 1 | ± 0.01 | 24 % |
| Charge quantization | held as a ring of 7 a, energy over 2 pi T a + 4 pi^2 c4/a, three runs | 1.0068 1.0069 1.0058 | 1 | ± 0.015 | 46 % |
| Charge quantization | the same, box of 16 a over box of 20 a | 0.99989 | 1 | ± 0.005 | 2 % |
| Charge quantization | the same, spacing 0.5 a over 0.4 a | 1.0011 | 1 | ± 0.01 | 11 % |
| Charge quantization | held as a ring of 9 a, energy over 2 pi T a + 4 pi^2 c4/a, three runs | 1.0051 1.0054 1.0043 | 1 | ± 0.015 | 36 % |
| Charge quantization | the same, box of 16 a over box of 20 a | 0.99973 | 1 | ± 0.005 | 5 % |
| Charge quantization | the same, spacing 0.5 a over 0.4 a | 1.0008 | 1 | ± 0.01 | 8 % |
| Charge quantization | 2E(4a) - 3E(6a) + E(10a), free of the tension, over 4 pi^2 c4/10a | 1.0527 1.0423 | 1 | ± 0.06 | 88 % |
| Charge quantization | surfaces inside every ring read 0, outside 1 | yes |  |  |  |
| Charge quantization | let go from 5 a, energy over that of the ball | 1.00003 1.00003 | 1 | ± 0.001 | 3 % |
| Charge quantization | and one charge | yes |  |  |  |
| Charge quantization | the ball over the radial equation | 0.99713 0.99817 | 1 | ± 0.004 | 72 % |
| Charge quantization | free faces: every surface reads 1, is cut, reads 0 (12 surfaces, 130 readings) | yes |  |  |  |
| Charge quantization | free faces: every surface reads 1, is cut, reads 0 (14 surfaces, 91 readings) | yes |  |  |  |
| Electric force | tail: density x r^4 / 2 c4 at 12, 14, 16 a | 1.0027 1.001 1.0006 | 1 | ± 0.01 | 27 % |
| Electric force | /E12/ d / 16 pi c4, the outside of the box added, all boxes and spacings, 12 a | 0.9989 to 1.0286 (12 values) | 1 | ± 0.03 | 95 % |
| Electric force | the same, 16 a | 1 to 1.0095 (12 values) | 1 | ± 0.012 | 79 % |
| Electric force | opposite charges, 12 a: energy in a box of 30 a over the prediction from 14 to 26 a | 1.00000 | 1 | ± 0.001 | 0 % |
| Electric force | opposite charges, 12 a: strength from five boxes alone, over that with the outside added | 0.9993 | 1 | ± 0.01 | 7 % |
| Electric force | equal charges, 12 a: energy in a box of 30 a over the prediction from 14 to 26 a | 1.00000 | 1 | ± 0.001 | 0 % |
| Electric force | equal charges, 12 a: strength from five boxes alone, over that with the outside added | 0.9998 | 1 | ± 0.01 | 2 % |
| Electric force | opposite charges, 16 a: energy in a box of 30 a over the prediction from 14 to 26 a | 0.99999 | 1 | ± 0.001 | 1 % |
| Electric force | opposite charges, 16 a: strength from five boxes alone, over that with the outside added | 0.9989 | 1 | ± 0.01 | 11 % |
| Electric force | equal charges, 16 a: energy in a box of 30 a over the prediction from 14 to 26 a | 0.99999 | 1 | ± 0.001 | 1 % |
| Electric force | equal charges, 16 a: strength from five boxes alone, over that with the outside added | 0.9994 | 1 | ± 0.01 | 6 % |
| Electric force, let go | equal charges let go: distance after 20, 30, 40 a/c over classical electrodynamics | 1.0007 1.0026 1.0027 | 1 | ± 0.01 | 27 % |
| Electric force, let go | nearer to it than to the same force without delay and radiation (1.041 1.047 1.046) | yes |  |  |  |
| Electric force, let go | energy in the box and at the walls over the start | 0.999997 1.000000 | 1 | ± 0.0001 | 3 % |
| Lorentz covariance | 0.3 c, spacing 0.33 a: speed kept | 0.99589 | 1 | ± 0.008 | 51 % |
| Lorentz covariance | 0.3 c, spacing 0.33 a: width along the path x gamma | 0.9976 | 1 | ± 0.01 | 24 % |
| Lorentz covariance | 0.3 c, spacing 0.33 a: width across | 0.9973 | 1 | ± 0.01 | 27 % |
| Lorentz covariance | 0.3 c, spacing 0.33 a: energy over gamma M | 0.99968 | 1 | ± 0.005 | 6 % |
| Lorentz covariance | 0.3 c, two finest grids, spacing to zero: speed kept | 0.99999 | 1 | ± 0.002 | 1 % |
| Lorentz covariance | 0.5 c, spacing 0.25 a: speed kept | 0.99756 | 1 | ± 0.008 | 30 % |
| Lorentz covariance | 0.5 c, spacing 0.25 a: width along the path x gamma | 0.9997 | 1 | ± 0.01 | 3 % |
| Lorentz covariance | 0.5 c, spacing 0.25 a: width across | 0.9997 | 1 | ± 0.01 | 3 % |
| Lorentz covariance | 0.5 c, spacing 0.25 a: energy over gamma M | 0.99939 | 1 | ± 0.005 | 12 % |
| Lorentz covariance | 0.5 c, two finest grids, spacing to zero: speed kept | 0.99998 | 1 | ± 0.002 | 1 % |
| Lorentz covariance | 0.6 c, spacing 0.25 a: speed kept | 0.99760 | 1 | ± 0.008 | 30 % |
| Lorentz covariance | 0.6 c, spacing 0.25 a: width along the path x gamma | 0.9994 | 1 | ± 0.01 | 6 % |
| Lorentz covariance | 0.6 c, spacing 0.25 a: width across | 0.999 | 1 | ± 0.01 | 10 % |
| Lorentz covariance | 0.6 c, spacing 0.25 a: energy over gamma M | 0.99900 | 1 | ± 0.005 | 20 % |
| Lorentz covariance | 0.6 c, two finest grids, spacing to zero: speed kept | 0.99999 | 1 | ± 0.002 | 0 % |
| Lorentz covariance | 0.8 c, spacing 0.20 a: speed kept | 0.99870 | 1 | ± 0.008 | 16 % |
| Lorentz covariance | 0.8 c, spacing 0.20 a: width along the path x gamma | 0.9994 | 1 | ± 0.01 | 6 % |
| Lorentz covariance | 0.8 c, spacing 0.20 a: width across | 0.9991 | 1 | ± 0.01 | 9 % |
| Lorentz covariance | 0.8 c, spacing 0.20 a: energy over gamma M | 0.99831 | 1 | ± 0.005 | 34 % |
| Lorentz covariance | 0.8 c, two finest grids, spacing to zero: speed kept | 0.99999 | 1 | ± 0.002 | 1 % |
| Spin-½ statistics | the axes turned once: odd (36 axes, 3 charges) | yes |  |  |  |
| Spin-½ statistics | turned twice: even (36 axes, 3 charges) | yes |  |  |  |
| Spin-½ statistics | distance of a winding from an integer | 3.331e-16 6.661e-16 6.661e-16 | 0 | ± 1e-06 | 0 % |
| Spin-½ statistics | energy over that of the ball | 0.99688 0.99815 0.99921 | 1 | ± 0.004 | 78 % |
| Spin-½ statistics | one charge on both surfaces, and no point of a path lost | yes |  |  |  |
| EM waves | speed over c, finest grid | 0.99752 | 1 | ± 0.004 | 62 % |
| EM waves | speed over c, all grids | 0.9975 0.9966 0.9924 | 1 | ± 0.01 | 76 % |
| EM waves | nearer to c on every finer grid | yes |  |  |  |
| EM waves | turn of the field's direction, degrees | -0.0029 to -1.421e-14 (15 values) | 0 | ± 0.1 | 3 % |
| EM waves | two that cross against the sum | 2.832e-05 5.936e-05 0.0001424 | 0 | ± 0.001 | 14 % |
| EM waves | with E.B of a third of the largest field squared | yes |  |  |  |
| Particle stability | one charge at every reading (120 readings) | yes |  |  |  |
| Particle stability | cooled down, energy over that of the ball, 30, 60, 100 % on two grids | 1.00034 1.00066 1.00104 1.00016 1.00031 1.00050 | 1 | ± 0.002 | 52 % |
| Antimatter + annihilation | first time without a charge, a/c | 11 12 | 12 | ± 3 | 33 % |
| Antimatter + annihilation | none seen from 20 to 40 a/c (last seen at [10.0, 11.0] a/c) | yes |  |  |  |
| Antimatter + annihilation | energy within 5 a of the middle at the end, over the start | 0.0964 0.0974 | 0.125 | ± 0.125 | 23 % |
| Antimatter + annihilation | energy in the box and at the walls over the start, smallest and largest | 0.9992 1.0045 | 1 | ± 0.012 | 37 % |

Against the author's record from before the merge ([`m5_82_author_record.json`](../data/m5_82_author_record.json)): the same 70 verdicts; no value differs by more than 4.3e-07 of its bar (let go from 5 a, energy over that of the ball).

## 4. Part B, integer 3372542408

34 of 34 lines, each printed with its expectation before the run. The closest to its bar: Lorentz covariance, 49 % of the bar (width along the path times gamma).

| Row | Line | Read | Expected | Bar | Share |
| --- | --- | --- | --- | --- | --- |
| Charge quantization | held open on a ring of 3.22 a, energy in c4/a | 41.1635 | 40.9931 | ± 0.4099 | 42 % |
| Charge quantization | held open on a ring of 5.33 a, energy in c4/a | 54.9141 | 54.8709 | ± 0.5487 | 8 % |
| Charge quantization | held open on a ring of 8.88 a, energy in c4/a | 83.2179 | 83.4636 | ± 0.8346 | 29 % |
| Charge quantization | every surface inside the ring reads 0, every one outside 1 | yes |  |  |  |
| Charge quantization | let go, energy | 31.9716 | 31.97 | ± 0.05 | 3 % |
| Charge quantization | and degree 1 | yes |  |  |  |
| Charge quantization | free faces: every surface around the core reads 1, then is cut, then 0, and never anything else (64 readings) | yes |  |  |  |
| Electric force | /E12/ d/16 pi c4, opposite charges 11.37 a apart | 1.02919 | 1.0277 | ± 0.007 | 22 % |
| Electric force | /E12/ d/16 pi c4, equal charges 11.93 a apart | 0.99916 | 0.9988 | ± 0.007 | 6 % |
| Electric force | /E12/ d/16 pi c4, opposite charges 15.60 a apart | 1.00549 | 1.0036 | ± 0.007 | 27 % |
| Electric force | /E12/ d/16 pi c4, equal charges 15.89 a apart | 1.00065 | 1 | ± 0.007 | 10 % |
| Electric force | let go at rest 12.60 a apart: distance after 24 a/c | 18.0854 | 18.1339 | ± 0.12 | 40 % |
| Electric force | and not what the same force and inertia give without delay and radiation (17.58) (followed for 24 a/c) | yes |  |  |  |
| Electric force | energy in the box and at the walls over the start, farthest from 1 | 1.000000 | 1 | ± 0.0001 | 0 % |
| Lorentz covariance | speed over the speed given | 0.99008 | 0.99 | ± 0.0015 | 8 % |
| Lorentz covariance | width along the path times gamma | 0.99804 | 1 | ± 0.009 | 22 % |
| Lorentz covariance | width across | 0.99791 | 1 | ± 0.009 | 23 % |
| Lorentz covariance | energy over gamma M | 0.99830 | 1 | ± 0.006 | 28 % |
| Lorentz covariance | speed over the speed given | 0.98944 | 0.9897 | ± 0.0015 | 16 % |
| Lorentz covariance | width along the path times gamma | 0.99555 | 1 | ± 0.009 | 49 % |
| Lorentz covariance | width across | 0.99640 | 1 | ± 0.009 | 40 % |
| Lorentz covariance | energy over gamma M | 0.99720 | 1 | ± 0.006 | 47 % |
| Spin-½ statistics | one turn: odd for each of 12 axes [-1, 1, -1, 1, -1, -1, 1, 1, 1, -1, -1, -1] | yes |  |  |  |
| Spin-½ statistics | two turns: even for each [-2, 2, -2, 2, -2, -2, 2, 2, 2, -2, -2, -2] | yes |  |  |  |
| Spin-½ statistics | the state is a relaxed charge, and no point of a path is lost (E 31.985, degree 11, 0 lost) | yes |  |  |  |
| EM waves | speed over c | 0.99421 | 0.9948 | ± 0.002 | 30 % |
| EM waves | direction at the end, degrees | 42.1004 | 42.1 | ± 0.1 | 0 % |
| EM waves | two that cross with E.B not zero add (to 9e-05 of the field) | yes |  |  |  |
| Particle stability | one charge at each reading, one every a/c (14 readings) | yes |  |  |  |
| Particle stability | cooled down, energy over that of the ball | 1.00005 | 1 | ± 0.002 | 2 % |
| Antimatter + annihilation | first time without a charge | 10 | 9.8 | ± 3 | 7 % |
| Antimatter + annihilation | one at each end at the start, none round both; read every a/c: none from 20 a/c on (surfaces at the start 110, last seen at 9.0) | yes |  |  |  |
| Antimatter + annihilation | energy within 5 a of the middle at the end, over the start | 0.1276 | 0.125 | ± 0.125 | 2 % |
| Antimatter + annihilation | energy in the box and at the walls over the start, farthest from 1 | 1.0033 | 1 | ± 0.012 | 28 % |

## 5. What this does not show

- **Charge.** The ring is held by fixing the field within 0.8 a of the line. The integer of a closed surface is a property of the declared field; the runs return what it costs to open a charge, what comes back, and how a charge leaves a box. Of the three surfaces read after a ring is let go, the one on the held faces cannot change. The exit runs move under friction everywhere.
- **Force.** Part of each strength "with the outside added" is a closed form for the field outside the box (31 to 84 % of it in part A, by the maintainers' reading). The lines that predict the box of 30 a from the smaller ones, and the tail, do not use it.
- **Lorentz.** The contracted charge in motion is a start. The lines read that it stays so; its energy is that of the start to 6e-5, so the line of the energy reads the start. A charge pushed from rest is not in this plan.
- **Spin.** The class is that of the axis field on one closed surface. No step of the motion takes part in the turn, and every field of degree one has this class.
- **Light.** The square of the curvature is declared. No more than ⚠️ is asked.
- **Stability.** Both surfaces read the whole degree of the box, which a pair formed inside would leave at 1.
- **Nothing here** is a moment, a clock, a size or a mass of the electron. The charge of this card is much wider than scattering allows (§ 8 of the plan).

## 6. The last table of `mutate17.py programs`

```text
kinds of lines, and the spoiled places that turned them OUT
  annihilation  energy in the box and at the walls over the start, farthest from #          walls
  annihilation  energy within # a of the middle at the end, over the start                  every_other, whole_box
  annihilation  first time without a charge                                                 equal_pair, equal_signs, every_other
  annihilation  one at each end at the start, none round both; read every a/c: none from #  blink, equal_pair, equal_signs, every_other
  charge        and degree #                                                                half_degree
  charge        every surface inside the ring reads #, every one outside #                  half_degree
  charge        free faces: every surface around the core reads #, then is cut, then #, and half_degree
  charge        held open on a ring of # a, energy in c#/a                                  tension
  charge        let go, energy                                                              tension
  check         degree: wrong readings of #                                                 degree_check
  check         energies: largest relative difference of the five terms                     flux_check, wrong_way
  check         forces: their work + the change of the energy, over the latter              current_check, flux_check, wrong_way
  check         gauge: largest relative change of the five terms                            wrong_way
  check         gauss: the law after # a/c, over its size before it was imposed             current_check
  check         outside: a cube of half width # a                                           outside
  check         points: wrong counts of # (found [#, #, #, #])                              half_points
  check         two_body: distance, largest relative difference                             slow_fall
  check         virial: ball, over its energy                                               steep_ball
  check         virial: line, over its energy                                               steep_line
  coulomb       and not what the same force and inertia give without delay and radiation (# drag
  coulomb       energy in the box and at the walls over the start, farthest from #          flux, strong_pull
  coulomb       let go at rest # a apart: distance after # a/c                              drag
  coulomb       |E#| d/# pi c#, equal charges # a apart                                     flux
  coulomb       |E#| d/# pi c#, opposite charges # a apart                                  flux
  light         direction at the end, degrees                                               one_way
  light         speed over c                                                                fast_light, glow, one_way
  light         two that cross with E.B not zero add                                        glow
  lorentz       energy over gamma M                                                         all_ways, short_gamma
  lorentz       lines printed: # of the # that the row owes                                 lost_line
  lorentz       speed over the speed given                                                  all_ways, heavy_lengths, short_gamma
  lorentz       width across                                                                all_ways, heavy_lengths
  lorentz       width along the path times gamma                                            all_ways, heavy_lengths, short_gamma
  spin          one turn: odd for each of # axes                                            half_turn, lost_axis
  spin          the state is a relaxed charge, and no point of a path is lost               lost_point, tension_spin
  spin          two turns: even for each                                                    half_turn, lost_axis
  stability     cooled down, energy over that of the ball                                   soft_current
  stability     one charge at each reading, one every a/c                                   half_degree_shaken, lost_reading, soft_current

34 of 34 spoiled places caught; 0 kinds of lines never OUT
```

## 7. How to repeat it

```bash
cd openwave/xperiments/m5_liquid_crystal/research/scripts/m5_82
python3 record17.py run OUT                         # 15 minutes here
python3 record17.py read OUT --json OUT/lines.json
python3 blind17.py 3372542408 --json blind.json     # 97 s here
```
