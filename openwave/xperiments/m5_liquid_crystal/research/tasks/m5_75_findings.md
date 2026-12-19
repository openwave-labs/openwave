# M5.75, findings: the kicked relaxation at 3/2 with the energy sampled on more angles than carry the field

## 1. What this is

> The record of [M5.75](m5_75_task_details.md) under its plan (the TASK PLANNING section, §§ 1 to 14), run from one frozen set of scripts, identity `3800ee5be2d4e9d141f5bd4bf0e1e0e38a4996f8c29200c5b254c269093d68b0` (the second read; a first read under `ed772a2424b0f8d59cda8e375021536b1f5d71421b9448e7da78ea03e932c2de` stopped before any run on a defect of the launcher's gate, § 11). It displaced the stored ½ line of key H-2 of the [M5.70](m5_70_hessian_findings.md) Hessian read along its pair-to-director and pair-to-time vectors at ν = 3/2 and descended the energy (F1), sampled on three times the carrying angles, on A24, A36, A48 and B24. Every descent stopped at its cap or by its factorizations, none at an endpoint: the ladder's outcome, the energy words and the word on the two spectator choices read NOT DECIDED, the end words NOT CONVERGED. Every control was met at its first try. Summary: [`m5_75_summary.json`](../data/m5_75_summary.json). Scripts: [`m5_75_energy.py`](../scripts/m5_75_energy.py) ((F1), (F2), (F4), (F5)), [`m5_75_descent.py`](../scripts/m5_75_descent.py) (R1, R2, the end test), [`m5_75_run.py`](../scripts/m5_75_run.py) (the starts, the carries, the controls, the readers, (F8), the words, the launcher), importing M5.74's [`m5_74_kick.py`](../scripts/m5_74_kick.py) and [`m5_74_run.py`](../scripts/m5_74_run.py) and the scripts they import unchanged; [`m5_75_report.py`](../scripts/m5_75_report.py) (a reader written after the words, outside the frozen set, sha256 `f8b4962021f7f0de059b793ed0208aee6ce92e4329e2012b9eb48e742f7a8b29`: the summary, the figures, this page's tables). The records of M5.70, M5.73 and M5.74 were not changed by this task (C-10).

## 2. The object, the energy and the method

**The object.** M5.74's ([plan](m5_74_task_details.md), § 1): key H-2 of the read (reading A2, $`K_\lambda / \sqrt{\kappa H}`$ = 0.051, δ = 0.03, ε = δ/10, the wall 8), its stored ½ line on the co-rotating polar grid, carried to four resolutions: A24, A36, A48 (grid A, 751 radial nodes, 24, 36, 48 carrying angles) and B24 (grid B, twice the radial density). The unknowns x are M5.74's: the axis's ten lab numbers, each free ring's samples, the wall ring and the Nyquist content held. The functional is M5.74's (E1), unchanged.

**The energy (F1) and its derivatives (F2).** With $`I_n`$ the exact spectral interpolation from the N carrying angles to n angles (no number added) and $`\mathsf C`$ the linear part of $`x \mapsto X`$:

```math
\Delta^{(n)} [x] = E_{\mathrm{PG}}^{(n)} \left[ I_n X(x) \right] - E_{\mathrm{PG}}^{(n)} \left[ X_{\mathrm{line}} \right] \quad \text{summed per sample} , \qquad n_E = 3N \qquad (F1)
```

```math
\nabla_x \Delta^{(n_E)} = \mathsf C^{\mathsf T} I_{n_E}^{\mathsf T} \ \nabla_Y E_{\mathrm{PG}}^{(n_E)} , \qquad \mathsf H = \mathsf C^{\mathsf T} I_{n_E}^{\mathsf T} \ \mathsf H_Y^{(n_E)} \ I_{n_E} \mathsf C \qquad (F2)
```

By (F3) of the plan the commutator term is exact on $`n \ge 2N - 1`$ angles and the trace part of the pin on $`n \ge N`$; the ordered-eigenvalue part of the pin and the term A2 are exact on no finite n. **The checks.**

```math
\frac{\left\lvert \Delta^{(2 n_E)} - \Delta^{(n_E)} \right\rvert}{10^{-3} \ \lvert \Delta^{(n_E)} \rvert + 10^{-12} \ \lvert E_{\mathrm{line}} \rvert} \le 1 \quad (F4) , \qquad \frac{\left\lvert \Delta_{12}^{(n_E)} - \Delta^{(n_E)} \right\rvert}{10^{-4} \ \lvert \Delta^{(n_E)} \rvert + 10^{-12} \ \lvert E_{\mathrm{line}} \rvert} \le 1 \quad (F5)
```

(F4) at every accepted step, every 10th iterate of R2's first phase and every end or stop; (F5) on 12 Gauss points per element at every 50th accepted step and every end or stop. A miss stops the run with SAMPLING NOT HELD or RADIAL SAMPLING NOT HELD.

**The routes.** R1, the record: a trust region in the metric $`\mathsf M = \mathsf H_{\mathrm{line}} + 10 \ \mathsf G`$ with the exact Hessian,

```math
s = \underset{\lVert s \rVert_{\mathsf M} \le r}{\mathrm{arg \ min}} \left( g^{\mathsf T} s + \tfrac{1}{2} s^{\mathsf T} \mathsf H s \right) , \qquad q = \frac{\Delta^{(n_E)} [x + s] - \Delta^{(n_E)} [x]}{g^{\mathsf T} s + \tfrac{1}{2} s^{\mathsf T} \mathsf H s} \qquad (F6)
```

with $`s = - (\mathsf H + \mu \mathsf M)^{-1} g`$, at most 12 trial factorizations per step, a step along negative curvature from a seed of size $`\nu_0`$, a round-off rule and a sector's own minimum (the plan's § 4); a step accepted when $`q \gt 10^{-4}`$; cap 300 steps on every rung. R2 on A24: L-BFGS-B (memory 50) in the metric $`\mathsf M`$, cap 10000 evaluations, then R1's trust region, cap 100 steps. The end test, both routes: $`\mathsf H + \sigma_b \mathsf G`$ factorizes ($`\sigma_b = 10^{-5}`$), (F4) and (F5) hold, and the half decrement is at most $`10^{-24} \lvert E_{\mathrm{line}} \rvert`$ (WITHIN THE BAND) or, after the 30 Newton steps of the round-off rule, at most $`10^{-16} \lvert E_{\mathrm{line}} \rvert`$ (AT ROUND-OFF).

**The starts.** M5.74's kicks (E3) at s = 0.01, with the common perturbation n now holding the numbers up to 5 (periodic) and 11/2 (antiperiodic), drawn from the generator seeded 7576 (7577 the second seed).

**The content, the fall and the ladder (F7), (F8).**

```math
w_m = \frac{\lVert P_m (x - x_{\mathrm{line}}) \rVert_{\mathsf G}^2}{\lVert x - x_{\mathrm{line}} \rVert_{\mathsf G}^2} , \qquad f_{\mathrm{top}} = \sum_{\lvert m \rvert \in \mathrm{top}} w_m , \qquad \bar m = \sum_m \lvert m \rvert \ w_m , \qquad \Phi = \Delta^{(n_E)} [x_{\mathrm{start}}] - \Delta^{(n_E)} [x] , \qquad D = - \Delta^{(n_E)} [x] \qquad (F7)
```

"top" the two top numbers of each kind on the rung (periodic N/2 − 1, N/2 − 2; antiperiodic (N − 1)/2, (N − 3)/2). The rule (F8), per record kick, at the ends or stops of R1:

| Outcome | Rule (F8), As The Plan's § 5 Writes It |
| --- | --- |
| A MINIMUM ON THE LADDER | an endpoint on every resolution; the description agreeing across the four; $`f_{\mathrm{top}} \le 10^{-3}`$ on each; the fall converged, $`\lvert \Phi_r - \Phi_{48} \rvert \le 10^{-2} \ \Phi_{48}`$ for r = 24 and 36; R2 on A24 at the same endpoint |
| MOVES TO THE GRID'S LIMIT | on A24, A36 and A48 an end or a stop with (F4) and (F5) held at every check, and: $`f_{\mathrm{top}} \ge 0.1`$ on each; $`\bar m_{36} / \bar m_{24} \ge 1.25`$ and $`\bar m_{48} / \bar m_{36} \ge 1.16`$; on each, $`\Phi \gt 10^{-2} \ \lvert \Delta^{(n_E)} \rvert + 10^{-11} \lvert E_{\mathrm{line}} \rvert`$ |
| NOT DECIDED | every other case, with what is missing named |

The words of the plan's § 7 follow from it: the energy (FALLS, FALLS ON EVERY RUNG, NOT DECIDED), the end (SPLITS THE SPECTATOR PAIR, ANOTHER ENDPOINT, MOVES TO THE GRID'S LIMIT, NOT RESOLVED IN THE GRID, NOT CONVERGED, NOT DECIDED), the two spectator choices (EQUAL, DIFFERENT, NOT DECIDED), each by the first line of its list that applies. The readouts are M5.74's O1 to O7 with (E6) and O8 to O12 (the plan's § 6).

**The equation-to-code map.** Line anchors in the tracked scripts, which equal their frozen copies (§ 11, the consistency checks).

| Term Or Rule | Function | Line |
| --- | --- | --- |
| $`I_n`$ and its adjoint | `interp_mats`, `Sampled` | [`m5_75_energy.py#L78`](../scripts/m5_75_energy.py#L78), [`#L122`](../scripts/m5_75_energy.py#L122) |
| (F1) and its gradient; the absolute energy (L1, L6) | `Sampled.energy`, `F1.delta`, `F1.delta_grad`, `F1.energy_abs` | [`#L166`](../scripts/m5_75_energy.py#L166), [`#L214`](../scripts/m5_75_energy.py#L214), [`#L218`](../scripts/m5_75_energy.py#L218), [`#L207`](../scripts/m5_75_energy.py#L207) |
| (F2): the projected blocks and the band | `proj_blocks`, `assemble_f2` | [`#L266`](../scripts/m5_75_energy.py#L266), [`#L309`](../scripts/m5_75_energy.py#L309) |
| (F4), (F5), O10 | `F1.check_f4`, `F1.check_f5`, `F1.o10` | [`#L227`](../scripts/m5_75_energy.py#L227), [`#L236`](../scripts/m5_75_energy.py#L236), [`#L245`](../scripts/m5_75_energy.py#L245) |
| M5.74's (E1), its local Hessian, the readers (E6), (E7), O7 | `PG`, `readouts`, `dist_e7`, `sections` | [`m5_74_kick.py#L302`](../scripts/m5_74_kick.py#L302), [`#L2397`](../scripts/m5_74_kick.py#L2397), [`#L2378`](../scripts/m5_74_kick.py#L2378), [`#L2464`](../scripts/m5_74_kick.py#L2464) |
| (F6): the shift rule, the step along negative curvature | `shift_rule`, `complete_negative` | [`m5_75_descent.py#L151`](../scripts/m5_75_descent.py#L151), [`#L226`](../scripts/m5_75_descent.py#L226) |
| R1, the round-off rule, the end test and its grades | `trust_region`, `_newton_phase`, `_end_test` | [`#L320`](../scripts/m5_75_descent.py#L320), [`#L592`](../scripts/m5_75_descent.py#L592), [`#L552`](../scripts/m5_75_descent.py#L552) |
| R2 | `route_two` | [`#L710`](../scripts/m5_75_descent.py#L710) |
| (E3), n, the seed w, the starts | `common_field`, `seed_w`, `start_of` | [`m5_75_run.py#L536`](../scripts/m5_75_run.py#L536), [`#L578`](../scripts/m5_75_run.py#L578), [`#L1085`](../scripts/m5_75_run.py#L1085) |
| the problems of the routes | `RecordProblem`, `SectorProblem` | [`#L601`](../scripts/m5_75_run.py#L601), [`#L702`](../scripts/m5_75_run.py#L702) |
| (F7), O8, O9, the flags | `weights_by_number`, `o8`, `o9`, `end_flags` | [`#L990`](../scripts/m5_75_run.py#L990), [`#L1029`](../scripts/m5_75_run.py#L1029), [`#L1016`](../scripts/m5_75_run.py#L1016), [`#L1035`](../scripts/m5_75_run.py#L1035) |
| a run of the pool, its readouts | `run_item`, `end_readouts` | [`#L1141`](../scripts/m5_75_run.py#L1141), [`#L1111`](../scripts/m5_75_run.py#L1111) |
| the carry L1 to L6, the pre-test | `carry` | [`#L1299`](../scripts/m5_75_run.py#L1299) |
| (F8), the description across resolutions | `ladder_rule`, `agree75`, `rung_record` | [`#L1471`](../scripts/m5_75_run.py#L1471), [`#L1425`](../scripts/m5_75_run.py#L1425), [`#L2971`](../scripts/m5_75_run.py#L2971) |
| the words of § 7, the tables against the statements | `words`, `against_statements` | [`#L1528`](../scripts/m5_75_run.py#L1528), [`#L1664`](../scripts/m5_75_run.py#L1664) |
| the controls | `control_C1`, `control_C2`, `control_C4`, `control_C5`, `control_C9`, `control_C10`, `control_C11`, `control_C12`, `control_C13`, `control_C14`; `c6_read`, `c6_failing`, `c7_run`, `c7_read` | [`#L1705`](../scripts/m5_75_run.py#L1705), [`#L1728`](../scripts/m5_75_run.py#L1728), [`#L1750`](../scripts/m5_75_run.py#L1750), [`#L1808`](../scripts/m5_75_run.py#L1808), [`#L1890`](../scripts/m5_75_run.py#L1890), [`#L2339`](../scripts/m5_75_run.py#L2339), [`#L2065`](../scripts/m5_75_run.py#L2065), [`#L2131`](../scripts/m5_75_run.py#L2131), [`#L2250`](../scripts/m5_75_run.py#L2250), [`#L2172`](../scripts/m5_75_run.py#L2172); [`#L2276`](../scripts/m5_75_run.py#L2276), [`#L2290`](../scripts/m5_75_run.py#L2290), [`#L1262`](../scripts/m5_75_run.py#L1262), [`#L2326`](../scripts/m5_75_run.py#L2326) |
| the final process, the prints | `final_process`, `compare_ends` | [`#L2987`](../scripts/m5_75_run.py#L2987), [`#L3071`](../scripts/m5_75_run.py#L3071) |
| the serial process, the launcher, the cut order | `serial`, `driver`, `cut_order` | [`#L2641`](../scripts/m5_75_run.py#L2641), [`#L2804`](../scripts/m5_75_run.py#L2804), [`#L2537`](../scripts/m5_75_run.py#L2537) |
| this page's tables, the summary, the figures, the checks of the record | `tables`, `summary`, `figures`, `consistency`, `ladder_clauses`, `node_sections`, `compare_reads` | [`m5_75_report.py#L1079`](../scripts/m5_75_report.py#L1079), [`#L765`](../scripts/m5_75_report.py#L765), [`#L867`](../scripts/m5_75_report.py#L867), [`#L667`](../scripts/m5_75_report.py#L667), [`#L586`](../scripts/m5_75_report.py#L586), [`#L636`](../scripts/m5_75_report.py#L636), [`#L446`](../scripts/m5_75_report.py#L446) |

## 3. The result in one table

| Item | Word (As words.json Gives It) | The Rule's Inputs And Clauses (words.json) |
| --- | --- | --- |
| the pair-to-director kick, the ladder's outcome (F8) | NOT DECIDED | missed for A MINIMUM ON THE LADDER: an endpoint on every resolution; missed for MOVES TO THE GRID'S LIMIT: A24: f_top below 0.1 (or missing); A36: f_top below 0.1 (or missing); A48: f_top below 0.1 (or missing) |
| the pair-to-director kick, the energy | NOT DECIDED | an endpoint on every resolution; A24: f_top below 0.1 (or missing); A36: f_top below 0.1 (or missing); A48: f_top below 0.1 (or missing) |
| the pair-to-director kick, the end | NOT CONVERGED | A24: CAP SPENT (the cap of 300 steps spent); A36: CAP SPENT (the cap of 300 steps spent); A48: CAP SPENT (the cap of 300 steps spent); B24: CAP SPENT (the cap of 300 steps spent) |
| the pair-to-time kick, the ladder's outcome (F8) | NOT DECIDED | missed for A MINIMUM ON THE LADDER: an endpoint on every resolution; missed for MOVES TO THE GRID'S LIMIT: A24: f_top below 0.1 (or missing); A36: f_top below 0.1 (or missing); A48: f_top below 0.1 (or missing) |
| the pair-to-time kick, the energy | NOT DECIDED | an endpoint on every resolution; A24: f_top below 0.1 (or missing); A36: f_top below 0.1 (or missing); A48: f_top below 0.1 (or missing) |
| the pair-to-time kick, the end | NOT CONVERGED | A24: CAP SPENT (the cap of 300 steps spent); A36: CAP SPENT (the cap of 300 steps spent); A48: CAP SPENT (the cap of 300 steps spent); B24: CAP SPENT (the cap of 300 steps spent) |
| the two spectator choices | NOT DECIDED | a kick whose energy word is not FALLS, resolved |

| Kick | Fall A24 / E_line | A36 | A48 | B24 | Spread e_Phi / E_line |
| --- | --- | --- | --- | --- | --- |
| pair-to-director | 0.5024 | 0.4983 | 0.4994 | 0.5 | 0.00956 |
| pair-to-time | 0.5096 | 0.5004 | 0.4992 | 0.502 | 0.0272 |

What each word licenses, in the plan's words. The ladder's outcome NOT DECIDED (§ 5): "every other case, with what is missing named"; it licenses "nothing". The energy word NOT DECIDED (§ 7, rule 5: "every other case, with what is missing named"): no statement is made on whether the kick lowers (F1) to a local minimum within the band (FALLS), and the word FALLS ON EVERY RUNG is not given. The plan's § 7 writes its license: "on each angular rung the descent from the kick lowered (F1) by the fall printed, an upper bound on the lowest (F1) reachable from the start; not an endpoint, nor a fall of the continuum"; and it gives that word only through the outcome MOVES TO THE GRID'S LIMIT (§ 7, the energy, rule 4). The end word NOT CONVERGED (§ 7, rule 8: "every other case | NOT CONVERGED, with each run's reason"): no statement is made on an endpoint, its spectator split, its pair-to-spectator residual or its sector. The two spectator choices NOT DECIDED (rule 1: "a kick whose energy word is not FALLS, resolved"): no statement is made on whether the two choices end at equal or different falls. By § 4's table, for a cap spent: "no endpoint, with the reason; the state saved; its energy an upper bound on the lowest (F1) reachable from the start; readouts 'at the stop'". So the energy at each stop below is an upper bound on the lowest (F1) reachable from its start on that resolution, with no endpoint word, and every readout of §§ 5 and 6 is "at the stop".

The plan's two outcomes did not cover what the runs did. On every rung the energy fell by about half the line's energy from the start, the content of the change stayed at the numbers 3/2 and 0, and no run reached an endpoint inside its cap. A MINIMUM ON THE LADDER asks endpoints, and MOVES TO THE GRID'S LIMIT asks the content at the top numbers, so the rule read NOT DECIDED and no energy word is given. The falls are printed below as upper bounds under § 4's table and carry no word.

The clauses of (F8), each with its inputs as the result files hold them. The rule's own lists (above) name the clauses it read. The clauses that the plan reads on endpoints read "not read: no endpoint" where no run has one, with their numbers left in the row as prints; the clauses of MOVES TO THE GRID'S LIMIT are read at ends or stops. The rows change no word:

| Kick | Outcome | Clause | As The Result Files Hold It | Met |
| --- | --- | --- | --- | --- |
| pair-to-director | A MINIMUM ON THE LADDER | an endpoint on every resolution | A24: CAP SPENT; A36: CAP SPENT; A48: CAP SPENT; B24: CAP SPENT | missed |
| pair-to-director | A MINIMUM ON THE LADDER | no flag AT THE ANGULAR LIMIT or AT THE INNER CUT (D-21) | A24: none; A36: none; A48: none; B24: none | not read: no endpoint |
| pair-to-director | A MINIMUM ON THE LADDER | the description agreeing across the four | no endpoint on any resolution | not read: no endpoint |
| pair-to-director | A MINIMUM ON THE LADDER | f_top <= 1e-3 on each | A24: 4.76e-08; A36: 1.66e-11; A48: 1.33e-12; B24: 4.32e-08 | not read: no endpoint |
| pair-to-director | A MINIMUM ON THE LADDER | the fall converged: abs(Phi_r - Phi_48) <= 1e-2 Phi_48, r = 24, 36 | A24: 0.00606; A36: 0.00216 | not read: no endpoint |
| pair-to-director | A MINIMUM ON THE LADDER | R2 on A24 at the same endpoint | R1: CAP SPENT; R2: FACTORIZATIONS SPENT | not read: no endpoint |
| pair-to-director | MOVES TO THE GRID'S LIMIT | on A24, A36, A48 an end or a stop with (F4) and (F5) held at every check | A24: yes; A36: yes; A48: yes | met |
| pair-to-director | MOVES TO THE GRID'S LIMIT | f_top >= 0.1 on each | A24: 4.76e-08; A36: 1.66e-11; A48: 1.33e-12 | missed |
| pair-to-director | MOVES TO THE GRID'S LIMIT | m_bar_36 / m_bar_24 >= 1.25 | 1.0003 | missed |
| pair-to-director | MOVES TO THE GRID'S LIMIT | m_bar_48 / m_bar_36 >= 1.16 | 1.0001 | missed |
| pair-to-director | MOVES TO THE GRID'S LIMIT | a fall resolved above the sampling: Phi > 1e-2 abs(Delta) + 1e-11 abs(E_line) on each | A24: Phi 3.115e-05 against 3.12e-07; A36: Phi 3.09e-05 against 3.09e-07; A48: Phi 3.096e-05 against 3.1e-07 | met |
| pair-to-time | A MINIMUM ON THE LADDER | an endpoint on every resolution | A24: CAP SPENT; A36: CAP SPENT; A48: CAP SPENT; B24: CAP SPENT | missed |
| pair-to-time | A MINIMUM ON THE LADDER | no flag AT THE ANGULAR LIMIT or AT THE INNER CUT (D-21) | A24: none; A36: none; A48: none; B24: none | not read: no endpoint |
| pair-to-time | A MINIMUM ON THE LADDER | the description agreeing across the four | no endpoint on any resolution | not read: no endpoint |
| pair-to-time | A MINIMUM ON THE LADDER | f_top <= 1e-3 on each | A24: 5.19e-09; A36: 3.35e-12; A48: 9.46e-14; B24: 4.84e-09 | not read: no endpoint |
| pair-to-time | A MINIMUM ON THE LADDER | the fall converged: abs(Phi_r - Phi_48) <= 1e-2 Phi_48, r = 24, 36 | A24: 0.0209; A36: 0.00242 | not read: no endpoint |
| pair-to-time | A MINIMUM ON THE LADDER | R2 on A24 at the same endpoint | R1: CAP SPENT; R2: CAP SPENT | not read: no endpoint |
| pair-to-time | MOVES TO THE GRID'S LIMIT | on A24, A36, A48 an end or a stop with (F4) and (F5) held at every check | A24: yes; A36: yes; A48: yes | met |
| pair-to-time | MOVES TO THE GRID'S LIMIT | f_top >= 0.1 on each | A24: 5.19e-09; A36: 3.35e-12; A48: 9.46e-14 | missed |
| pair-to-time | MOVES TO THE GRID'S LIMIT | m_bar_36 / m_bar_24 >= 1.25 | 1.0001 | missed |
| pair-to-time | MOVES TO THE GRID'S LIMIT | m_bar_48 / m_bar_36 >= 1.16 | 0.9994 | missed |
| pair-to-time | MOVES TO THE GRID'S LIMIT | a fall resolved above the sampling: Phi > 1e-2 abs(Delta) + 1e-11 abs(E_line) on each | A24: Phi 3.16e-05 against 3.16e-07; A36: Phi 3.102e-05 against 3.1e-07; A48: Phi 3.095e-05 against 3.1e-07 | met |

## 4. How each descent ended

Every R1 run ended CAP SPENT at its 300th step. R2's pair-to-director run spent its 10000 evaluations in L-BFGS-B and then ended FACTORIZATIONS SPENT at the first step of its trust region (none of the 12 trial factorizations succeeded); R2's pair-to-time run spent its 10000 evaluations and then its 100 steps. Per run, the steps against the cap, the accepted steps, the steps along negative curvature, the factorizations and the solve pairs, the fall from the run's own start Φ and the drop below the line D over $`\lvert E_{\mathrm{line}} \rvert`$, and the counts of values below the three shifts (the line's own count L5 on the same resolution in brackets):

| Run | Res. | Kick | Seed | Route | Reason | Steps Against The Cap | Accepted | Along Negative Curvature | Factorizations, Solve Pairs | Fall Phi / E_line | Drop D / E_line | Counts At -1e-6, -1e-5, -1e-4 (The Line's L5) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `R1_A24_dir+` | A24 | pair-to-director + | 7576 | R1 | CAP SPENT: the cap of 300 steps spent | 300/300 | 215 | 143 | 2237, 4149 | 0.5024 | 0.5024 | 1070, 962, 893 (88) |
| `R1_A24_dir+_n0` | A24 | pair-to-director + | none (n = 0) | R1 | CAP SPENT: the cap of 300 steps spent | 300/300 | 216 | 166 | 2553, 4585 | 0.5028 | 0.5028 | 1026, 916, 848 (88) |
| `R1_A24_dir+_n7577` | A24 | pair-to-director + | 7577 | R1 | CAP SPENT: the cap of 300 steps spent | 300/300 | 217 | 157 | 2207, 4405 | 0.4983 | 0.4983 | 1042, 934, 865 (88) |
| `R1_A24_dir-` | A24 | pair-to-director − | 7576 | R1 | CAP SPENT: the cap of 300 steps spent | 300/300 | 214 | 151 | 2100, 4268 | 0.502 | 0.502 | 1068, 959, 890 (88) |
| `R1_A24_dir-_n0` | A24 | pair-to-director − | none (n = 0) | R1 | CAP SPENT: the cap of 300 steps spent | 300/300 | 216 | 166 | 2553, 4585 | 0.5028 | 0.5028 | 1026, 916, 848 (88) |
| `R1_A24_time+` | A24 | pair-to-time + | 7576 | R1 | CAP SPENT: the cap of 300 steps spent | 300/300 | 208 | 169 | 2133, 4617 | 0.5096 | 0.5096 | 1671, 1561, 1488 (88) |
| `R1_A24_time+_n0` | A24 | pair-to-time + | none (n = 0) | R1 | CAP SPENT: the cap of 300 steps spent | 300/300 | 214 | 168 | 2537, 4580 | 0.5005 | 0.5005 | 1498, 1388, 1318 (88) |
| `R1_A24_time+_n7577` | A24 | pair-to-time + | 7577 | R1 | CAP SPENT: the cap of 300 steps spent | 300/300 | 208 | 130 | 2154, 3842 | 0.5052 | 0.5052 | 1787, 1675, 1605 (88) |
| `R1_A36_dir+` | A36 | pair-to-director + | 7576 | R1 | CAP SPENT: the cap of 300 steps spent | 300/300 | 211 | 144 | 2183, 4115 | 0.4983 | 0.4983 | 1519, 1360, 1251 (136) |
| `R1_A36_time+` | A36 | pair-to-time + | 7576 | R1 | CAP SPENT: the cap of 300 steps spent | 300/300 | 210 | 159 | 2192, 4463 | 0.5004 | 0.5004 | 2183, 2021, 1913 (136) |
| `R1_A48_dir+` | A48 | pair-to-director + | 7576 | R1 | CAP SPENT: the cap of 300 steps spent | 300/300 | 210 | 148 | 2135, 4210 | 0.4994 | 0.4994 | 1997, 1782, 1647 (184) |
| `R1_A48_time+` | A48 | pair-to-time + | 7576 | R1 | CAP SPENT: the cap of 300 steps spent | 300/300 | 209 | 139 | 2139, 4008 | 0.4992 | 0.4992 | 3074, 2849, 2712 (184) |
| `R1_B24_dir+` | B24 | pair-to-director + | 7576 | R1 | CAP SPENT: the cap of 300 steps spent | 300/300 | 210 | 169 | 2229, 4659 | 0.5 | 0.5 | 1352, 1222, 1105 (88) |
| `R1_B24_time+` | B24 | pair-to-time + | 7576 | R1 | CAP SPENT: the cap of 300 steps spent | 300/300 | 213 | 163 | 2199, 4543 | 0.502 | 0.502 | 1990, 1851, 1737 (88) |
| `R2_A24_dir+` | A24 | pair-to-director + | 7576 | R2 | FACTORIZATIONS SPENT: none of the 12 trial factorizations succeeded | L-BFGS-B 10001/10000 evaluations (9731 iterations); trust region 0/100 | 0 | 0 | 13, 0 | 0.001372 | 0.001374 | 9473, 9420, 9353 (88) |
| `R2_A24_time+` | A24 | pair-to-time + | 7576 | R2 | CAP SPENT: the cap of 100 steps spent | L-BFGS-B 10001/10000 evaluations (9726 iterations); trust region 100/100 | 72 | 51 | 796, 1459 | 0.5309 | 0.5309 | 705, 598, 535 (88) |

What the files show about the state at the stop: the start's distance below the line, the fall of the last step and the mean fall per step over the last 10, the last 50 and the first 50 steps (each over $`\lvert E_{\mathrm{line}} \rvert`$; a rejected last step falls by 0), the steps that rose, the largest (F4) ratio at any accepted step and the (F4) and (F5) ratios at the stop, the sector reading, the flags:

| Run | Start Below The Line / E_line | Last Step's Change / E_line | Mean Change Per Step, Last 10 | Last 50 | First 50 | Steps That Rose | Largest (F4) Ratio At A Step | (F4) Ratio At The Stop | (F5) Ratio At The Stop | Sector (A_other) | Flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `R1_A24_dir+` | 1.43e-06 | −0.000702 | −0.000348 | −0.000266 | −0.00644 | 0 | 3.1e-08 | 3.5e-12 | 1.1e-11 | between (398) | none |
| `R1_A24_dir+_n0` | 1.43e-06 | −8.37e-05 | −0.000296 | −0.000266 | −0.00644 | 0 | 1.4e-08 | 1.5e-11 | 2.2e-12 | stays in its sector (1.49e-49) | none |
| `R1_A24_dir+_n7577` | 1.43e-06 | −0.000355 | −0.000126 | −0.000323 | −0.00644 | 0 | 9.7e-09 | 1.3e-12 | 0 | between (45.5) | none |
| `R1_A24_dir-` | 1.43e-06 | −0.000176 | −0.000295 | −0.000285 | −0.00644 | 0 | 2.2e-08 | 2.2e-13 | 4.4e-12 | between (379) | none |
| `R1_A24_dir-_n0` | 1.43e-06 | −8.37e-05 | −0.000296 | −0.000266 | −0.00644 | 0 | 1.4e-08 | 1.5e-11 | 2.2e-12 | stays in its sector (1.49e-49) | none |
| `R1_A24_time+` | 1.43e-06 | −5.98e-05 | −0.000193 | −0.000278 | −0.00632 | 0 | 2.4e-08 | 2.1e-13 | 0 | leaves its sector (2.38e+03) | none |
| `R1_A24_time+_n0` | 1.43e-06 | 0 (rejected) | −0.000278 | −0.0003 | −0.00632 | 0 | 2.9e-09 | 9.6e-12 | 4.4e-12 | stays in its sector (0) | none |
| `R1_A24_time+_n7577` | 1.43e-06 | 0 (rejected) | −0.000182 | −0.000293 | −0.00631 | 0 | 8e-09 | 1.6e-11 | 4.3e-12 | between (29.6) | none |
| `R1_A36_dir+` | 1.43e-06 | −0.000309 | −0.00029 | −0.000295 | −0.00618 | 0 | 2.1e-09 | 5.5e-12 | 6.6e-12 | between (417) | none |
| `R1_A36_time+` | 1.43e-06 | 0 (rejected) | −0.000274 | −0.000314 | −0.00613 | 0 | 2.9e-09 | 7.5e-11 | 4.4e-12 | between (682) | none |
| `R1_A48_dir+` | 1.43e-06 | −0.000707 | −0.00035 | −0.000284 | −0.00605 | 0 | 1.3e-08 | 5e-12 | 2.2e-12 | between (424) | none |
| `R1_A48_time+` | 1.43e-06 | 0 (rejected) | −0.000292 | −0.000273 | −0.00625 | 0 | 1e-08 | 2.1e-11 | 4.4e-12 | between (659) | none |
| `R1_B24_dir+` | 1.44e-06 | −0.000354 | −0.000312 | −0.000287 | −0.00646 | 0 | 2.8e-08 | 6.6e-12 | 8.7e-12 | between (865) | none |
| `R1_B24_time+` | 1.44e-06 | −0.00139 | −0.000417 | −0.000322 | −0.00665 | 0 | 1.2e-08 | 3.1e-11 | 2.2e-12 | between (619) | none |
| `R2_A24_dir+` | 1.43e-06 | none | none | none | none | 0 | none | 3.5e-11 | 7.3e-10 | between (22) | none |
| `R2_A24_time+` | 1.43e-06 | −0.0102 | −0.0026 | −0.00636 | −0.00422 | 0 | 0.66 | 0.66 | 6.5e-05 | between (952) | none |

The facts these tables hold, as ranges over the runs named. No step of any run raised the energy. The mean change of the energy per step over the last 10 and over the last 50 steps is negative on every R1 run and on R2's pair-to-time run; four R1 runs ended on a rejected step, and R2's pair-to-director run took no step (named below). (F4) and (F5) held at every check of every run. R2's pair-to-time trust region read (F4) at 0.66 of its bar at its stop and at its largest, against at most 3.1e-08 on the R1 runs, and (F5) at 6.5e-05; the difference of its energy on 6N and on 3N angles grew by the orders of ten printed along its accepted steps (the descent figure's last panel); its first trial step read the change and the q printed and was rejected. Its fall, the largest of any run, is the one fall of the record whose sampling check stood within a factor of two of its bar:

| Fact | Value |
| --- | --- |
| the fall Phi / E_line, every R1 run | 0.4983 to 0.5096 |
| steps that rose, every run | 0 |
| the mean change of the energy per step / E_line, last 10 steps, R1 | −0.000417 to −0.000126 |
| the same, last 50 steps, R1 | −0.000323 to −0.000266 |
| the same, first 50 steps, R1 | −0.00665 to −0.00605 |
| the mean change per step / E_line, last 10 and last 50 steps, R2 pair-to-time (its trust region) | −0.0026, −0.00636 |
| the runs that ended on a rejected step | R1_A24_time+_n0, R1_A24_time+_n7577, R1_A36_time+, R1_A48_time+ |
| the runs that took no step | R2_A24_dir+ |
| the largest (F4) ratio at an accepted step, R1 | 3.1e-08 |
| the largest (F4) ratio at a stop, R1 | 7.5e-11 |
| the largest (F5) ratio at a check or a stop, R1 | 1.3e-11 |
| the largest (F4) ratio of R2's first phase | 1.1e-10 |
| R2 pair-to-time, its trust region: (F4) ratio at the stop and largest at an accepted step (bar 1) | 0.66, 0.66 |
| R2 pair-to-time, its trust region: (F5) ratio at the stop | 6.5e-05 |
| R2 pair-to-time, its trust region: abs(Delta on 6N - Delta on 3N) / E_line at its first and its last accepted step (orders of ten between them) | 8.5e-18, 0.00035 (13.6) |
| R2 pair-to-time, its trust region's first trial step: Delta / E_line, q, accepted | 1.89e+09 (Delta 1.17e+05), −1.07e+08, no |
| the largest fall Phi / E_line of any run, and its run | 0.5309, R2_A24_time+ |
| accepted steps, R1 | 208 to 217 |
| steps along negative curvature, R1 | 130 to 169 |
| factorizations, R1 | 2100 to 2553 |
| solve pairs, R1 | 3842 to 4659 |
| the count below -1e-5 at the stop, R1 on A24 (the line's L5) | 916 to 1675 (88) |
| the count below -1e-5 at the stop, R1 on A36 (the line's L5) | 1360 to 2021 (136) |
| the count below -1e-5 at the stop, R1 on A48 (the line's L5) | 1782 to 2849 (184) |
| the count below -1e-5 at the stop, R1 on B24 (the line's L5) | 1222 to 1851 (88) |
| the largest minus the smallest fall / E_line over the four rungs, pair-to-director | 0.00411 |
| the largest minus the smallest fall / E_line over the four rungs, pair-to-time | 0.0104 |

The energy along every descent, on 3N angles (lines) and on 6N angles at the (F4) checks (open markers), and the difference of the two at every accepted step; each curve ends at the stop, not at an endpoint:

![The drop below the line over the line's energy against the trust-region step: R1 on A24, A36, A48 and B24 for the two record kicks with the cap of 300 marked; R1 on A24 for the second sign, the second seed and the runs with n = 0 (the two n = 0 runs overlap); R2 on A24 in its L-BFGS-B part (every 10th iterate) and in its trust region (pair-to-time; the pair-to-director run took no step); and the absolute difference between the energy on 6N and on 3N angles at every accepted step. Each curve ends at the stop, with no endpoint.](../plots/m5_75_descent.png)

## 5. Where the fall sits

**Per term (O10).** The change from the line at the stop by term, on 3N, 6N and 12N angles and on 12 Gauss points per element, each over $`\lvert E_{\mathrm{line}} \rvert`$, with M5.74's lab-frame energy on 96 lab angles beside:

| Kick | Res. | Term | 3N Angles | 6N | 12N | 3N, 12 Gauss Points |
| --- | --- | --- | --- | --- | --- | --- |
| pair-to-director | A24 | the commutator | −0.008329705 | −0.008329705 | −0.008329705 | −0.008329705 |
| pair-to-director | A24 | A2 | −0.3259707 | −0.3259707 | −0.3259707 | −0.3259707 |
| pair-to-director | A24 | pin | −0.1681038 | −0.1681038 | −0.1681038 | −0.1681038 |
| pair-to-director | A24 | all three | −0.5024042 | −0.5024042 | −0.5024042 | −0.5024042 |
| pair-to-director | A24 | the lab frame, 96 lab angles: (E - E_line) | −0.5024042 |  |  |  |
| pair-to-director | A36 | the commutator | −0.007499935 | −0.007499935 | −0.007499935 | −0.007499935 |
| pair-to-director | A36 | A2 | −0.3241767 | −0.3241767 | −0.3241767 | −0.3241767 |
| pair-to-director | A36 | pin | −0.1666225 | −0.1666225 | −0.1666225 | −0.1666225 |
| pair-to-director | A36 | all three | −0.4982991 | −0.4982991 | −0.4982991 | −0.4982991 |
| pair-to-director | A36 | the lab frame, 96 lab angles: (E - E_line) | −0.4982991 |  |  |  |
| pair-to-director | A48 | the commutator | −0.007841664 | −0.007841664 | −0.007841664 | −0.007841664 |
| pair-to-director | A48 | A2 | −0.324427 | −0.324427 | −0.324427 | −0.324427 |
| pair-to-director | A48 | pin | −0.1671108 | −0.1671108 | −0.1671108 | −0.1671108 |
| pair-to-director | A48 | all three | −0.4993794 | −0.4993794 | −0.4993794 | −0.4993794 |
| pair-to-director | A48 | the lab frame, 96 lab angles: (E - E_line) | −0.4993794 |  |  |  |
| pair-to-director | B24 | the commutator | −0.007877436 | −0.007877436 | −0.007877436 | −0.007877436 |
| pair-to-director | B24 | A2 | −0.3248485 | −0.3248485 | −0.3248485 | −0.3248485 |
| pair-to-director | B24 | pin | −0.1672643 | −0.1672643 | −0.1672643 | −0.1672643 |
| pair-to-director | B24 | all three | −0.4999902 | −0.4999902 | −0.4999902 | −0.4999902 |
| pair-to-director | B24 | the lab frame, 96 lab angles: (E - E_line) | −0.4999902 |  |  |  |
| pair-to-time | A24 | the commutator | −0.01059219 | −0.01059219 | −0.01059219 | −0.01059219 |
| pair-to-time | A24 | A2 | −0.3279933 | −0.3279933 | −0.3279933 | −0.3279933 |
| pair-to-time | A24 | pin | −0.1709858 | −0.1709858 | −0.1709858 | −0.1709858 |
| pair-to-time | A24 | all three | −0.5095713 | −0.5095713 | −0.5095713 | −0.5095713 |
| pair-to-time | A24 | the lab frame, 96 lab angles: (E - E_line) | −0.5095713 |  |  |  |
| pair-to-time | A36 | the commutator | −0.007927283 | −0.007927283 | −0.007927283 | −0.007927283 |
| pair-to-time | A36 | A2 | −0.3250407 | −0.3250407 | −0.3250407 | −0.3250407 |
| pair-to-time | A36 | pin | −0.1673897 | −0.1673897 | −0.1673897 | −0.1673897 |
| pair-to-time | A36 | all three | −0.5003577 | −0.5003577 | −0.5003577 | −0.5003577 |
| pair-to-time | A36 | the lab frame, 96 lab angles: (E - E_line) | −0.5003577 |  |  |  |
| pair-to-time | A48 | the commutator | −0.007719759 | −0.007719759 | −0.007719759 | −0.007719759 |
| pair-to-time | A48 | A2 | −0.324417 | −0.324417 | −0.324417 | −0.324417 |
| pair-to-time | A48 | pin | −0.1670153 | −0.1670153 | −0.1670153 | −0.1670153 |
| pair-to-time | A48 | all three | −0.4991521 | −0.4991521 | −0.4991521 | −0.4991521 |
| pair-to-time | A48 | the lab frame, 96 lab angles: (E - E_line) | −0.4991521 |  |  |  |
| pair-to-time | B24 | the commutator | −0.008371092 | −0.008371092 | −0.008371092 | −0.008371092 |
| pair-to-time | B24 | A2 | −0.325574 | −0.325574 | −0.325574 | −0.325574 |
| pair-to-time | B24 | pin | −0.1680666 | −0.1680666 | −0.1680666 | −0.1680666 |
| pair-to-time | B24 | all three | −0.5020118 | −0.5020118 | −0.5020118 | −0.5020118 |
| pair-to-time | B24 | the lab frame, 96 lab angles: (E - E_line) | −0.5020118 |  |  |  |

**By number (O8).** $`f_{\mathrm{top}}`$, its periodic and antiperiodic parts, the mean number $`\bar m`$, the weights at the numbers 0 and 3/2 and at the two top numbers of each kind, at the start, at steps 10, 30 and 100, and at step 300, which is the stop:

| Kick | Res. | When | f_top | Periodic Part | Antiperiodic Part | Mean Number | w At 0 | w At 3/2 | w At The Two Top Periodic | w At The Two Top Antiperiodic |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pair-to-director | A24 | start | 1.16e-24 | 1.16e-24 | 8.25e-33 | 1.5 | 8.27e-14 | 1 | 6.1e-25, 5.5e-25 | 2.8e-33, 5.5e-33 |
| pair-to-director | A24 | step 10 | 1.33e-21 | 2.81e-24 | 1.33e-21 | 1.49986 | 9.67e-05 | 1 | 1.4e-25, 2.7e-24 | 2.9e-27, 1.3e-21 |
| pair-to-director | A24 | step 30 | 6.05e-09 | 1.95e-21 | 6.05e-09 | 1.35651 | 0.0959 | 0.904 | 8.4e-23, 1.9e-21 | 5.6e-22, 6.1e-09 |
| pair-to-director | A24 | step 100 | 1.81e-08 | 1.08e-12 | 1.81e-08 | 1.38469 | 0.0773 | 0.922 | 4.9e-13, 5.8e-13 | 7.7e-12, 1.8e-08 |
| pair-to-director | A24 | step 300 (the stop) | 4.76e-08 | 2.62e-12 | 4.76e-08 | 1.39783 | 0.0686 | 0.931 | 9.3e-13, 1.7e-12 | 5.5e-12, 4.8e-08 |
| pair-to-director | A36 | start | 7.9e-25 | 7.9e-25 | 2.31e-32 | 1.5 | 8.27e-14 | 1 | 4.2e-25, 3.7e-25 | 8.1e-33, 1.5e-32 |
| pair-to-director | A36 | step 10 | 6.55e-26 | 6.44e-26 | 1.1e-27 | 1.49986 | 9.67e-05 | 1 | 3.5e-26, 3e-26 | 6.8e-31, 1.1e-27 |
| pair-to-director | A36 | step 30 | 5.27e-11 | 4.3e-24 | 5.27e-11 | 1.35428 | 0.0974 | 0.902 | 1.6e-24, 2.7e-24 | 1.3e-23, 5.3e-11 |
| pair-to-director | A36 | step 100 | 7.77e-11 | 5.7e-14 | 7.77e-11 | 1.38464 | 0.0773 | 0.922 | 2.8e-14, 2.9e-14 | 6e-14, 7.8e-11 |
| pair-to-director | A36 | step 300 (the stop) | 1.66e-11 | 7.38e-15 | 1.66e-11 | 1.39819 | 0.0683 | 0.931 | 4e-15, 3.3e-15 | 7e-14, 1.7e-11 |
| pair-to-director | A48 | start | 4.82e-25 | 4.82e-25 | 1.16e-32 | 1.5 | 8.27e-14 | 1 | 2.4e-25, 2.4e-25 | 3.4e-33, 8.2e-33 |
| pair-to-director | A48 | step 10 | 5.34e-26 | 5.34e-26 | 8.32e-31 | 1.49986 | 9.67e-05 | 1 | 2.7e-26, 2.6e-26 | 4.3e-31, 4e-31 |
| pair-to-director | A48 | step 30 | 2.45e-12 | 3.3e-25 | 2.45e-12 | 1.35428 | 0.0974 | 0.902 | 4.6e-26, 2.8e-25 | 4.4e-25, 2.5e-12 |
| pair-to-director | A48 | step 100 | 7.67e-13 | 6.52e-17 | 7.67e-13 | 1.38467 | 0.0773 | 0.922 | 3.2e-17, 3.3e-17 | 1.1e-16, 7.7e-13 |
| pair-to-director | A48 | step 300 (the stop) | 1.33e-12 | 2.5e-16 | 1.33e-12 | 1.39834 | 0.0682 | 0.932 | 1.8e-16, 6.5e-17 | 8.6e-16, 1.3e-12 |
| pair-to-director | B24 | start | 1.02e-24 | 1.02e-24 | 8.14e-33 | 1.5 | 8.22e-14 | 1 | 5.3e-25, 4.9e-25 | 3.2e-33, 5e-33 |
| pair-to-director | B24 | step 10 | 1.38e-21 | 2.76e-24 | 1.38e-21 | 1.49985 | 9.73e-05 | 1 | 1.3e-25, 2.6e-24 | 2.9e-27, 1.4e-21 |
| pair-to-director | B24 | step 30 | 5.18e-09 | 3.82e-21 | 5.18e-09 | 1.35769 | 0.0951 | 0.905 | 8.7e-23, 3.7e-21 | 7e-22, 5.2e-09 |
| pair-to-director | B24 | step 100 | 1.45e-08 | 6.23e-12 | 1.45e-08 | 1.38544 | 0.0768 | 0.923 | 5.3e-12, 9.3e-13 | 1.3e-11, 1.5e-08 |
| pair-to-director | B24 | step 300 (the stop) | 4.32e-08 | 3.15e-11 | 4.31e-08 | 1.39866 | 0.068 | 0.932 | 7.3e-12, 2.4e-11 | 1.5e-10, 4.3e-08 |
| pair-to-time | A24 | start | 1.07e-24 | 1.07e-24 | 7.9e-33 | 1.5 | 8.27e-14 | 1 | 5.7e-25, 4.9e-25 | 3e-33, 4.9e-33 |
| pair-to-time | A24 | step 10 | 1.35e-21 | 9.48e-24 | 1.34e-21 | 1.49986 | 9.68e-05 | 1 | 1.4e-25, 9.3e-24 | 7.3e-27, 1.3e-21 |
| pair-to-time | A24 | step 30 | 4.42e-09 | 4.26e-22 | 4.42e-09 | 1.35419 | 0.0974 | 0.902 | 3.5e-23, 3.9e-22 | 7.7e-22, 4.4e-09 |
| pair-to-time | A24 | step 100 | 3.73e-09 | 5.17e-13 | 3.73e-09 | 1.38553 | 0.0767 | 0.923 | 1.7e-13, 3.5e-13 | 3.3e-12, 3.7e-09 |
| pair-to-time | A24 | step 300 (the stop) | 5.19e-09 | 3.67e-13 | 5.19e-09 | 1.39856 | 0.068 | 0.932 | 1.8e-13, 1.9e-13 | 7.4e-13, 5.2e-09 |
| pair-to-time | A36 | start | 8.2e-25 | 8.2e-25 | 2.44e-32 | 1.5 | 8.27e-14 | 1 | 4.4e-25, 3.8e-25 | 8.9e-33, 1.5e-32 |
| pair-to-time | A36 | step 10 | 6.78e-26 | 6.67e-26 | 1.11e-27 | 1.49986 | 9.68e-05 | 1 | 3.9e-26, 2.8e-26 | 4e-31, 1.1e-27 |
| pair-to-time | A36 | step 30 | 4.64e-11 | 8.51e-24 | 4.64e-11 | 1.35421 | 0.0974 | 0.902 | 4.9e-24, 3.6e-24 | 2e-23, 4.6e-11 |
| pair-to-time | A36 | step 100 | 5.25e-12 | 6.65e-21 | 5.25e-12 | 1.38534 | 0.0768 | 0.923 | 3.7e-21, 3e-21 | 2.2e-20, 5.3e-12 |
| pair-to-time | A36 | step 300 (the stop) | 3.35e-12 | 9.47e-16 | 3.35e-12 | 1.39877 | 0.0679 | 0.932 | 5.5e-16, 4e-16 | 3.5e-15, 3.3e-12 |
| pair-to-time | A48 | start | 4.87e-25 | 4.87e-25 | 1.16e-32 | 1.5 | 8.27e-14 | 1 | 2.5e-25, 2.4e-25 | 3.7e-33, 7.9e-33 |
| pair-to-time | A48 | step 10 | 4.4e-26 | 4.4e-26 | 8.35e-31 | 1.49986 | 9.68e-05 | 1 | 2.6e-26, 1.8e-26 | 4.2e-31, 4.1e-31 |
| pair-to-time | A48 | step 30 | 2e-12 | 1.56e-24 | 2e-12 | 1.35421 | 0.0974 | 0.902 | 7.1e-26, 1.5e-24 | 7.3e-25, 2e-12 |
| pair-to-time | A48 | step 100 | 4.72e-13 | 3.14e-16 | 4.71e-13 | 1.38434 | 0.0775 | 0.922 | 1.4e-16, 1.7e-16 | 3.7e-16, 4.7e-13 |
| pair-to-time | A48 | step 300 (the stop) | 9.46e-14 | 9.03e-16 | 9.37e-14 | 1.39793 | 0.0684 | 0.931 | 5.2e-16, 3.8e-16 | 2.9e-15, 9.1e-14 |
| pair-to-time | B24 | start | 1.01e-24 | 1.01e-24 | 7.87e-33 | 1.5 | 8.22e-14 | 1 | 4.9e-25, 5.2e-25 | 3e-33, 4.8e-33 |
| pair-to-time | B24 | step 10 | 1.4e-21 | 9.43e-24 | 1.39e-21 | 1.49985 | 9.75e-05 | 1 | 1.3e-25, 9.3e-24 | 7.3e-27, 1.4e-21 |
| pair-to-time | B24 | step 30 | 5.95e-09 | 4.8e-22 | 5.95e-09 | 1.35414 | 0.0975 | 0.902 | 7e-23, 4.1e-22 | 7.8e-22, 6e-09 |
| pair-to-time | B24 | step 100 | 3.06e-09 | 1.03e-12 | 3.06e-09 | 1.38541 | 0.0768 | 0.923 | 4.3e-13, 6e-13 | 6.7e-12, 3.1e-09 |
| pair-to-time | B24 | step 300 (the stop) | 4.84e-09 | 9.27e-12 | 4.83e-09 | 1.39884 | 0.0678 | 0.932 | 1.3e-12, 8e-12 | 2.1e-11, 4.8e-09 |

**By radius (O9).** The fractions of $`\lVert x - x_{\mathrm{line}} \rVert_{\mathsf G}^2`$ in the radial bands at the stop:

| Kick | Res. | rho <1e-5 | rho 1e-5 to 1e-3 | rho 1e-3 to 1e-2 | rho 1e-2 to 0.1 | rho 0.1 to 1 | rho 1 to 4 | rho >=4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pair-to-director | A24 | 1.3e-10 | 8.84e-06 | 0.00162 | 0.208 | 0.791 | 9.63e-07 | 1.52e-19 |
| pair-to-director | A36 | 1.22e-10 | 8.79e-06 | 0.00163 | 0.21 | 0.789 | 9.31e-07 | 1.52e-19 |
| pair-to-director | A48 | 1.23e-10 | 8.77e-06 | 0.00162 | 0.209 | 0.789 | 9.42e-07 | 1.52e-19 |
| pair-to-director | B24 | 1.26e-10 | 8.57e-06 | 0.00167 | 0.212 | 0.786 | 9.93e-07 | 2.16e-20 |
| pair-to-time | A24 | 1.32e-10 | 8.73e-06 | 0.00159 | 0.203 | 0.795 | 1.03e-06 | 2.16e-20 |
| pair-to-time | A36 | 1.26e-10 | 8.8e-06 | 0.00162 | 0.209 | 0.79 | 9.47e-07 | 1.41e-20 |
| pair-to-time | A48 | 1.22e-10 | 8.78e-06 | 0.00163 | 0.209 | 0.789 | 9.38e-07 | 1.32e-20 |
| pair-to-time | B24 | 1.28e-10 | 8.56e-06 | 0.00166 | 0.211 | 0.787 | 1.01e-06 | 2.96e-20 |

The facts, as ranges over the eight record stops: A2 and the pin carry the fall, the commutator a small part, alike on 3N, 6N and 12N angles, on 12 Gauss points and in the lab frame; the content stayed at the numbers the kick and its products hold (3/2 and 0), moved toward 0 between steps 10 and 30, and put almost nothing at the two top numbers of any rung; by radius most of the change lies between 0.01 and 1.

| Fact | Value |
| --- | --- |
| the commutator at the stop on 3N angles / E_line | −0.0106 to −0.0075 |
| A2 at the stop on 3N angles / E_line | −0.328 to −0.324 |
| the pin at the stop on 3N angles / E_line | −0.171 to −0.167 |
| all three at the stop on 3N angles / E_line | −0.51 to −0.498 |
| the largest difference of a term on 6N, 12N angles or 12 Gauss points from 3N / E_line | 1.6e-13 |
| the lab-frame change (96 lab angles, the state's energy minus the line's) against the (F1) change on 3N angles, largest difference / E_line | 1.1e-13 |
| (E1) on the N carrying angles (M5.74's reader) against E_line + Delta on 3N angles, largest difference / E_line | 1.1e-07 |
| w at 3/2 at the stop | 0.931 to 0.932 |
| w at 0 at the stop | 0.0678 to 0.0686 |
| f_top at the stop | 9.5e-14 to 4.8e-08 |
| the mean number at the start | 1.5 to 1.5 |
| the mean number at step 30 | 1.354 to 1.358 |
| the mean number at the stop | 1.398 to 1.399 |
| O9 at the stop, rho 0.1 to 1 | 0.786 to 0.795 |
| O9 at the stop, rho 1e-2 to 0.1 | 0.203 to 0.212 |

![The content of the change from the line by co-rotating number, w_m of (F7), on a logarithmic scale, at the start and at steps 10, 30, 100 and 300 (the stop), for the two record kicks on A24, A36, A48 and B24; the two top numbers of each kind dotted; the held Nyquist number left out. The stops are no endpoints.](../plots/m5_75_ladder.png)

## 6. The other readouts at the stop

Per record kick and resolution, as the plan labels them (M5.74's § 5): O1 the drop D in the energy's units, O2 the split (E6) with its carrier and signs and the change of the spectator gap, O3 the sector reading. The second table prints three energies of the state at the stop: M5.73's lab-frame energy on 96 lab angles; (F1)'s, the line's energy plus the change on 3N angles; and the energy M5.74's reader computes, (E1) on the N carrying angles, which differs from the other two by up to the amount § 5's facts print:

| Kick | Res. | O1 Drop D | O2 S_d | S_t | P_3 | P_4 | Sigma | Carrier | Its Signs | Gap Change | O3 A_other | Sector |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pair-to-director | A24 | 3.1152e-05 | 1.19e-05 | −1.05e-16 | 0.000186 | 8.88e-16 | 0.000186 | director-like (lambda_(3)) | +1, +1 | −1.19e-05 | 398 | between |
| pair-to-director | A36 | 3.0897e-05 | 1.19e-05 | −1.07e-16 | 0.000192 | 8.88e-16 | 0.000192 | director-like (lambda_(3)) | +1, +1 | −1.19e-05 | 417 | between |
| pair-to-director | A48 | 3.0964e-05 | 1.19e-05 | −1.05e-16 | 0.000195 | 3.55e-15 | 0.000195 | director-like (lambda_(3)) | +1, +1 | −1.19e-05 | 424 | between |
| pair-to-director | B24 | 3.1001e-05 | 1.2e-05 | −1.08e-16 | 0.000192 | 8.88e-16 | 0.000192 | director-like (lambda_(3)) | +1, +1 | −1.2e-05 | 865 | between |
| pair-to-time | A24 | 3.1596e-05 | 1.61e-16 | 3.91e-06 | 1.62e-09 | 0.000182 | 0.000182 | time-like (lambda_(4)) | +1, +1 | 3.91e-06 | 2.38e+03 | leaves its sector |
| pair-to-time | A36 | 3.1025e-05 | 1.73e-16 | 3.93e-06 | 8.88e-16 | 0.000184 | 0.000184 | time-like (lambda_(4)) | +1, +1 | 3.93e-06 | 682 | between |
| pair-to-time | A48 | 3.095e-05 | 1.8e-16 | 3.91e-06 | 1.11e-15 | 0.000186 | 0.000186 | time-like (lambda_(4)) | +1, +1 | 3.91e-06 | 659 | between |
| pair-to-time | B24 | 3.1127e-05 | 1.62e-16 | 3.96e-06 | 1.33e-15 | 0.000177 | 0.000177 | time-like (lambda_(4)) | +1, +1 | 3.96e-06 | 619 | between |

| Kick | Res. | O4 A_ps | Director Part | Time Part | O5 Largest Tilt | Zero Radius | O6 W | Family Fractions (Periodic, Anti) | Top-Number Fractions (Periodic, Anti) | Inner-Cut Fraction | Rotation Diagnostic | Lab-Frame Energy (96 Lab Angles) | (F1): E_line + Delta On 3N Angles | (E1) On The N Carrying Angles (M5.74's Reader) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pair-to-director | A24 | 1.58e+03 | 1.58e+03 | 428 | 0.00012 | 1e-07 | 1.52e-19 | 7.03e-06, 3.96e-05 | 2.62e-12, 4.76e-08 | 1.3e-10 | 2.1e-12 | 3.0853815e-05 | 3.0853815e-05 | 3.0853815e-05 |
| pair-to-director | A36 | 1.57e+03 | 1.57e+03 | 452 | 0.000119 | 0 | 1.52e-19 | 5.1e-29, 0 | 7.38e-15, 1.66e-11 | 1.22e-10 | 1.36e-11 | 3.1108355e-05 | 3.1108355e-05 | 3.1108348e-05 |
| pair-to-director | A48 | 1.57e+03 | 1.57e+03 | 457 | 0.00012 | 1.51e-07 | 1.52e-19 | 2.12e-12, 5.9e-12 | 2.5e-16, 1.33e-12 | 1.23e-10 | 2.38e-12 | 3.104137e-05 | 3.104137e-05 | 3.104137e-05 |
| pair-to-director | B24 | 1.57e+03 | 1.57e+03 | 926 | 0.00012 | 1.08e-06 | 2.16e-20 | 7.04e-06, 4e-05 | 3.15e-11, 4.31e-08 | 1.26e-10 | 6.66e-12 | 3.1002548e-05 | 3.1002548e-05 | 3.100255e-05 |
| pair-to-time | A24 | 1.62e+03 | 2.04e+03 | 1.62e+03 | 1.33e-05 | 1e-07 | 2.16e-20 | 7.05e-06, 3.91e-05 | 3.67e-13, 5.19e-09 | 1.32e-10 | 5.47e-13 | 3.0409412e-05 | 3.0409412e-05 | 3.0409413e-05 |
| pair-to-time | A36 | 1.58e+03 | 713 | 1.58e+03 | 1.3e-05 | 0 | 1.41e-20 | 4.2e-29, 0 | 9.47e-16, 3.35e-12 | 1.26e-10 | 5.86e-13 | 3.0980711e-05 | 3.0980711e-05 | 3.0980711e-05 |
| pair-to-time | A48 | 1.57e+03 | 671 | 1.57e+03 | 1.3e-05 | 1.28e-07 | 1.32e-20 | 1.1e-12, 2.87e-12 | 9.03e-16, 9.37e-14 | 1.22e-10 | 1.35e-13 | 3.1055466e-05 | 3.1055466e-05 | 3.1055466e-05 |
| pair-to-time | B24 | 1.58e+03 | 638 | 1.58e+03 | 1.31e-05 | 1.93e-07 | 2.96e-20 | 7.06e-06, 3.97e-05 | 9.27e-12, 4.83e-09 | 1.28e-10 | 1.51e-12 | 3.0877205e-05 | 3.0877205e-05 | 3.0877205e-05 |

O7, the sections on the disk of radius 0.5, at the start (A24) and at the stop on each resolution; the largest value of each panel on A24:

| Run | When | lambda_(3) - 1 | lambda_(4) - g | Weak Half-Gap | w, Pair-To-Director | w, Pair-To-Time |
| --- | --- | --- | --- | --- | --- | --- |
| `R1_A24_dir+` | start | 1e-09 | 5.3e-12 | 0.014 | 3.1e-05 | 1.2e-11 |
| `R1_A24_dir+` | stop | 0.00019 | 8.9e-16 | 0.014 | 0.015 | 2.9e-09 |
| `R1_A24_time+` | start | 9.4e-12 | 3.3e-10 | 0.014 | 1.4e-11 | 3.1e-05 |
| `R1_A24_time+` | stop | 1.6e-09 | 0.00018 | 0.014 | 5.3e-08 | 0.015 |

![The sections of O7 for the pair-to-director + and the pair-to-time + record kicks: the start on A24 and the stop on A24, A36, A48 and B24; columns the director-like eigenvalue minus 1, the time-like eigenvalue minus g, the weak half-gap, and the size of the pair-to-director and pair-to-time entries; each panel on its own color scale. The start panels were read by this reader from the stored start field, the stop panels are the stored sections. The stops are no endpoints.](../plots/m5_75_sections.png)

No stop carried a flag (AT THE ANGULAR LIMIT, REACHES THE WALL, AT THE INNER CUT, ENERGY ROSE). The radial profiles of O2 were not stored by the record.

## 7. The controls

Every control ran under the record's identity and was met at its first try; each failing input failed. The serial controls had also run, each met at its first try, in the first read (§ 11), which the tries rule does not count. C-6 and C-7 were read after the pool.

| Control | Tries (Read) | Met | Read | Known Answer, Bar (The Plan) | Failing Input, As It Read | Guards | Already Read (The Plan) | A Reproduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C-1 | 1 met (first read), 1 met | yes | A24: 3.9e-16; A36: 5.9e-16; A48: 9.8e-16; B24: 2e-15; B36: 1.8e-15; B48: 1.4e-15 | M5.74's C-1 with (F1) on 3N angles: IE-G within 1e-13 relative on the closed form on A and B at 24, 36, 48 carrying angles | D_phi without (1/2) [J, .] (derived): relative errors 0.2, 0.2, 0.2, 0.2, 0.2, 0.2 | L1, L6, every energy | M5.74's go, on (E1) at 24 and 48 (A24 and A48 3.9e-16, B24 1.8e-15): equal on (F1) by (F3); 36 not read | 24 and 48: equal by (F3) to M5.74's |
| C-2 | 1 met (first read), 1 met | yes | 6.3e-11 of the largest entry, 60 entries, smallest gap 0.16 | central differences of (F1) on toy fields carried by 24 angles with content at every number (seed 7581), within 1e-6 of the largest entry | the gradient on the 3N samples taken at every third sample in place of the adjoint (derived): 0.35 | both routes | none | no |
| C-3 | 1 met (first read), 1 met | yes | (a) 8.7e-15, per entry 2.9e-12; (b) at most 5.2e-16; (c) at most 6.9e-16, per entry at most 9.1e-13 | M5.74's C-3, unchanged | M5.74's: 0.0049, per entry 6: not met | L2, L4, both routes | M5.74's go, every part met, its failing input read (a reproduction) | a reproduction of M5.74's reading |
| C-4 | 1 met (first read), 1 met | yes | (a) at most 1.1e-08; (b) at most 1.1e-11 | (a) products with random vectors (seed 7582) against central differences of (F2) at a toy point with gaps of order one, within 1e-6; (b) at the closed form along Re[Z e^{i nu phi}] against the read's block, within 1e-10 relative, at nu = 1/2, 3/2, 7/2 and n = 0, 1, 3 | the projection by the interpolation on N in place of 3N angles (derived): (a) 0.63, 0.59, 0.75 | L4, L5, both routes | (b): M5.74's go on N angles (at most 5.8e-12), equal by (F3); (a) none | (b): equal by (F3) to M5.74's |
| C-5 | 1 met (first read), 1 met | yes | (i) ENDPOINT WITHIN THE BAND after 50 steps, largest deviation of abs(y_i) from 1: 0, change −20; (ii) count 20; (iii) ENDPOINT WITHIN THE BAND, distance 4.3e-23; (iv) energies 0 apart, mirror 0 | 20 decoupled double wells started exactly at the saddle: (i) an endpoint with every abs(y_i) within 1e-10 of 1 and the change within 1e-12 of -20; (ii) at y = 0 the end test reads not an endpoint, its count below -sigma_b equal to 20; (iii) a stable chain returns; (iv) M5.74's chain two-well: mirror endpoints, energies equal within 1e-9 | (i) the step along negative curvature removed: the run stays at y = 0 for its 300 steps; (ii) the end test on the decrement alone: it reads an endpoint (derived): (i) CAP SPENT after 300 steps at the saddle; (ii) reads ENDPOINT | both routes, every endpoint | (iv) M5.74's go (P5); (i) to (iii) none (Q7 at 12 wells, other seeds, the page's rule: WITHIN THE BAND after 16 and 17 steps, every abs(y_i) equal to 1) | (iv): a reproduction of M5.74's P5 |
| C-6 | 1 met | yes | 519 iterates per sign equal to the bit under the director flip; the energies at the stops equal to the bit | on A24, the pair-to-director kick with n = 0, both signs by R1 to their ends or stops: every iterate of the - sign the image by D of the + sign's, equal to the bit (a signed zero read as zero), and the energies at the ends or stops equal to the bit | M5.74's: a term breaking the flip, 1e-12 of the energy, linear in a13 at one node (derived): the iterates part (7 iterates per sign, at ring 514) | every word | the failing input: M5.74's go (the iterates parted after one damped step); the kick with n = 0: M5.74's go by its own route | no |
| C-7 | read after the pool | yes | C7_A24_s2: RETURNS TO THE LINE; C7_A24_s0: RETURNS TO THE LINE | M5.74's C-7 with (F1), by R1: RETURNS TO THE LINE in the line's own sector at s = 0.01 and s = 1 | M5.74's: the same start with the end test over all ten entries (derived): C7_A24_s2: the end test over all ten entries fails; C7_A24_s0: the end test over all ten entries fails | the end test's return | the starts: M5.74's go (returns by its driver; the failing input NO RETURN) | no |
| C-8 | 1 met (first read), 1 met | yes | block 234 at −1e-06: 716 (716); block 354 at −1e-06: 1046 (1046); block 474 at −1e-06: 1387 (1387); the same at the other shifts; L5 met on A24, A36, A48, B24 | M5.74's C-8, unchanged, at 24, 36 and 48 angles | M5.74's: the counts differ from the known | the counts, L5 | 24 and 48: M5.74's go (a reproduction); 36 not read | 24 and 48: a reproduction of M5.74's reading |
| C-9 | 1 met (first read), 1 met | yes | (a) Sigma 0, A_ps 0; (b) S_d 0.0271335252 against 0.0271335252; (c) 0.01, 0.01, 0.01; (d) on the scan d 0, off it d 4.3e-10 (the bar of M5.74 section 14); (e) DIFFERENT, (e') DIFFERENT; (f) at most 1.9e-16; (g) 16 of 16 planted cases as planted; (h) 1.1e-16 | M5.74's C-9 (a) to (e) with M5.74 section 14's bars; (f) w_m, f_top, m_bar on fields with planted spectra (seed 7584) within 1e-10; (g) the rule (F8) on planted sets, one meeting each outcome and one missing each clause; (h) O9 on fields with planted fractions in each radial band, within 1e-10 | the number of a periodic sample read as half-integer: (f) misses; the bands' edges shifted by one node: (h) misses (derived): (b) S_d reads 0; (d) alpha read −0.375; (f) 0.099; (h) 0.11 | the readouts, every word | (a) to (e): M5.74's go, with (d)'s reading off the scan known (M5.74 section 15); (f) to (h) none | (a) to (e): a reproduction of M5.74's |
| C-10 | 1 met (first read), 1 met | yes | 15787 files; the listing after the pool identical, 0 differences | M5.74's C-10, with research/checkpoints/m5_74/run/ added to the listing | M5.74's: one byte changed in a toy folder: the listings differ | every word | M5.74's go, on its listing | M5.74's listing, extended |
| C-11 | 1 met (first read), 1 met | yes | 13 stops: every one above its start on its own 3N angles (13 of 13); above the line where M5.74's read found it (13 of 13 agree); the 4N value against M5.74's within 6.9e-17; the lab frame on 3N lab angles within 9.8e-16 (relative to E_line) | M5.74's 13 stops of path I with the perturbation: (F1) on each stop's own resolution rates every one above its start, and the ten found above the line above it; it reproduces that read's change on 4N angles within 1e-9 abs(E_line), and M5.73's lab-frame density on 3N lab angles agrees with (F1) within 1e-9 abs(E_line) | (F1) with n_E = N: it reproduces M5.74's ratings below the start (derived): below the start on N angles at 13 of 13 | the energy, every word | M5.74's read after the words: every stop on 2N and 4N angles and on 96 lab angles, six of them on 3N by an evaluation of its own (a reproduction) | a reproduction of M5.74's read after the words |
| C-12 | 1 met (first read), 1 met | yes | crossing: ratio 51.957 (closed form 51.957), fires; no crossing: ratio 0, holds | the pin alone on the toy grid of 30 radii, u = (delta/4) cos 9 phi: (F4)'s ratio is 52.0, it must fail; with u = (delta/4)(2 + cos 9 phi) the ratio is 0 to round-off, it must pass | (F4) read against Delta^(n_E) itself in place of Delta^(2 n_E): it never fires (derived): ratio 0: never fires | SAMPLING NOT HELD, every word | none (Q8 at numbers 6, 7, 10: closed form and code agree to every printed digit) | no |
| C-13 | 1 met (first read), 1 met | yes | (a) MOVES TO THE GRID'S LIMIT (falls 2440.2, 13920, 46640; below u = 0 at the end 2440.2, 13920, 46640); (b) A MINIMUM ON THE LADDER (falls 10.667, 10.703, 10.703; below u = 0 at the end 10.667, 10.703, 10.703); (c) MOVES TO THE GRID'S LIMIT (falls 0.66117, 0.66436, 0.66541; below u = 0 at the end 0.66117, 0.66436, 0.66541); (c') NOT DECIDED (falls 0.023985, 0.015961, 0.012186; below u = 0 at the end 0.73637, 0.79147, 0.82034) | one ring at 24, 36, 48 angles, by R1 and R2: (a) MOVES TO THE GRID'S LIMIT (band minimum one wave at the top number, energy -M^4/6); (b) A MINIMUM ON THE LADDER (one wave at number 4, fall 32/3 on 24, larger by 3.4e-3 of it on 36 and 48); (c) MOVES TO THE GRID'S LIMIT; (c') from T3: endpoints at number 3 whose falls differ by 0.10 across the rungs, NOT DECIDED | each case is another's failing input; and (F8) without its convergence clause reads (c') as A MINIMUM ON THE LADDER (derived): (c') without the convergence clause reads A MINIMUM ON THE LADDER | section 5, every word | (c) and (c'): the audit's probe at these parameters (band minima at numbers 3 to 4, falls 0.736, 0.791, 0.828; from a small start, top-number minima); (a) and (b): none (Q6 at other parameters, exact by scaling) | (c) and (c'): a reproduction of the audit's probe |
| C-14 | 1 met (first read), 1 met | yes | inside: ratio 93.447 (closed form 93.447), fires; at a node: ratio 2e-12, holds | the pin alone, u linear on element 15 crossing zero at t = 0.37: (F5)'s ratio 93.5, it must fail; the crossing at a node: the ratio 0 to round-off, it must pass | (F5) read with 6 points on both sides: it never fires (derived): ratio 0: never fires | RADIAL SAMPLING NOT HELD, every word | none (Q8 at t = 0.29 and 0.5: ratios 33 and 47) | no |

**The inputs that ran at a control's own input before the freeze.** The plan's § 8: "a control run on its own input before the freeze is recorded with its reading, and no bar of it can change after that reading". Six, each in its control's record:

| Control | Part | Reading (The Control's Record) |
| --- | --- | --- |
| C-1 |  | its A24 row (the closed form at delta 0.03 on grid A, (F1) on 72 angles against IE-G) was read before the freeze in a test chain on a toy line's carry: 3.9e-16 relative; no bar changed after it |
| C-5 |  | (iii) the stable chain and (iv) M5.74's chain two-well at their own inputs ran before the freeze inside C-5's code at 12 wells (seed 333): both met; no bar changed after it |
| C-9 | (a) to (e) | (a) to (e), M5.74's control at its own toys, ran before the freeze in the selftest: met |
| C-9 | (g) | (g), the rule (F8) at its own planted sets (15 cases), ran before the freeze in the selftest: every case read as planted |
| C-10 |  | its listing code ran before the freeze on the three stored folders (the second listing of a toy run folder in a test chain on a toy line): 15787 entries, identical to the listing it had just written; its cache check read not met there (the toy folder's caches lie outside it); no bar changed after it |
| C-14 |  | its pass case (the crossing at a node, t = 0) ran before the freeze in the selftest: ratio 2.0e-12, held; no bar changed after it |
| every serial control (C-1 to C-5, C-8 to C-14) and the four carries | the first read | ran at their own inputs under the first identity, each met at its first try; kept whole, compared with the record (section 11), not counted as tries (E-2) |

**C-6's bit comparison.** The two signs of the pair-to-director kick with n = 0 ran 300 steps each; the 519 iterate hashes of the − sign equal the director-flipped hashes of the + sign's, and the energies at the stops are equal to the bit (−3.11794144935e-05, the fall 0.50285 of $`\lvert E_{\mathrm{line}} \rvert`$). Its failing input parted the iterates in 7 iterates per sign. **C-7's return**:

| Run | s | End | Steps | Distance / a | Delta At The End | C-7 Word | End Test Over All Ten Entries Passes, Count Below -1e-5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `C7_A24_s2` | 0.01 | ENDPOINT (WITHIN THE BAND) | 4 | 9.7e-12 | 1e-22 | RETURNS TO THE LINE | no, count 88 |
| `C7_A24_s0` | 1 | ENDPOINT (WITHIN THE BAND) | 35 | 2.7e-14 | −6.3e-23 | RETURNS TO THE LINE | no, count 88 |

**C-10's listings**, the first before any import of a script of record, the second after the last run of the pool ended (read by the final process), the third at the driver's exit:

| Listing | Files | Digest | Identical To The First | Differences |
| --- | --- | --- | --- | --- |
| the first, before any import | 15787 | 1e052775610822e1... | yes | 0 |
| after the pool | 15787 | 1e052775610822e1... | yes | 0 |
| exit | 15787 | 1e052775610822e1... | yes | 0 |

Beside the plan-time numbers: C-12 read 51.957 against the plan's 52.0 and C-14 93.447 against 93.5; C-5 (i) reached its endpoint in 50 steps on 20 wells, where Q7 read 16 and 17 steps on 12 wells with a dense subproblem; C-13 is marked "a reproduction" of a plan-time probe; on A48 from T3 its (c′) ended 0.82034 below u = 0, where the plan's entry prints 0.828, which is the band minimum, another quantity (24 and 36 angles: 0.73637 and 0.79147 against 0.736 and 0.791).

## 8. The carries and the pre-test

On each resolution, before any kick, every check met and both vectors carried; every stored profile's sha256 matched its end file. L1 and L6 against their bar $`10^{-13}`$, L2 against $`10^{-24}`$, L3 against $`10^{-6}`$, L4 against $`10^{-8}`$, L5 due at 88, 136, 184, 88:

| Res. | L1 (F1) At The Line (Relative To IE-G) | L6 Relative | L2 Half Decrement / E | L3 Met (Dir, Time) | L4 Relative (Dir, Time) | L5 Count (Due) | Stored Values (Dir, Time) | Other Pair's Weight |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A24 | 6.200578001e-05 (6.6e-16) | 4.4e-16 | 2e-27 | yes, yes | 2.5e-10, 4.1e-11 | 88 (88) | −5.680795867, −5.681091571 | 3.2e-11, 4.7e-13 |
| A36 | 6.200578001e-05 (4.4e-16) | 2.2e-16 | 4.5e-27 | yes, yes | 2.5e-10, 4.1e-11 | 136 (136) | −5.680795867, −5.681091571 | 3.2e-11, 4.7e-13 |
| A48 | 6.200578001e-05 (2.2e-16) | 0 | 8e-27 | yes, yes | 2.5e-10, 4.2e-11 | 184 (184) | −5.680795867, −5.681091571 | 3.2e-11, 4.7e-13 |
| B24 | 6.200388608e-05 (1.1e-15) | 2.2e-16 | 7.6e-27 | yes, yes | 9e-11, 2.3e-10 | 88 (88) | −5.68072644, −5.681022157 | 7.8e-12, 7.4e-12 |

| Res. | Vector | a(1e-2) | R At s = 1e-2, 1e-2.5, 1e-3 ((F1)) | Word | R By lab_change | Word | Delta(a) - Delta(-a) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A24 | pair-to-director | 5.59e-06 | 0.99972303, 0.99997231, 0.99999727 | MET | 0.99972303, 0.9999723, 0.99999723 | MET | 0, 0, 0 |
| A24 | pair-to-time | 5.594e-06 | 0.99972267, 0.99997227, 0.99999723 | MET | 0.99972267, 0.99997227, 0.99999723 | MET | 0, 0, 0 |
| A36 | pair-to-director | 5.59e-06 | 0.99972303, 0.99997231, 0.99999727 | MET | 0.99972303, 0.9999723, 0.99999723 | MET | 0, 0, 0 |
| A36 | pair-to-time | 5.594e-06 | 0.99972267, 0.99997227, 0.99999723 | MET | 0.99972267, 0.99997227, 0.99999723 | MET | 0, 0, 0 |
| A48 | pair-to-director | 5.59e-06 | 0.99972303, 0.99997231, 0.99999727 | MET | 0.99972303, 0.9999723, 0.99999723 | MET | 0, 0, 0 |
| A48 | pair-to-time | 5.594e-06 | 0.99972267, 0.99997227, 0.99999723 | MET | 0.99972267, 0.99997227, 0.99999723 | MET | 0, 0, 0 |
| B24 | pair-to-director | 5.606e-06 | 0.99972146, 0.99997215, 0.99999726 | MET | 0.99972146, 0.99997215, 0.99999721 | MET | 0, 0, 0 |
| B24 | pair-to-time | 5.61e-06 | 0.9997211, 0.99997211, 0.99999721 | MET | 0.9997211, 0.99997211, 0.99999721 | MET | 0, 0, 0 |

## 9. The second route, the second seed, the second sign, the runs with n = 0

These are prints, with no word. With no endpoint the final process read every comparison "no endpoint", and (E7) was evaluated on none of them:

| Print | As words.json Gives It | The Two Runs' Words |
| --- | --- | --- |
| the second seed, pair-to-director | no endpoint | CAP SPENT, CAP SPENT |
| R2 against R1, pair-to-director | no endpoint | CAP SPENT, FACTORIZATIONS SPENT |
| the second seed, pair-to-time | no endpoint | CAP SPENT, CAP SPENT |
| R2 against R1, pair-to-time | no endpoint | CAP SPENT, CAP SPENT |
| the second sign (pair-to-director, with n) | no endpoint | CAP SPENT, CAP SPENT |

| Group | Run | Word | Delta At The Stop | Fall / E_line | Drop / E_line | Mean Number | f_top |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pair-to-director, A24 | `R1_A24_dir+` | CAP SPENT | −3.11519646905e-05 | 0.5024 | 0.5024 | 1.3978 | 4.8e-08 |
| pair-to-director, A24 | `R1_A24_dir+_n7577` | CAP SPENT | −3.08980185138e-05 | 0.49831 | 0.49831 | 1.3973 | 4.5e-08 |
| pair-to-director, A24 | `R1_A24_dir-` | CAP SPENT | −3.11297463026e-05 | 0.50204 | 0.50205 | 1.3977 | 4.9e-08 |
| pair-to-director, A24 | `R1_A24_dir+_n0` | CAP SPENT | −3.11794144935e-05 | 0.50285 | 0.50285 | 1.3981 | 4.7e-08 |
| pair-to-director, A24 | `R1_A24_dir-_n0` | CAP SPENT | −3.11794144935e-05 | 0.50285 | 0.50285 | 1.3981 | 4.7e-08 |
| pair-to-director, A24 | `R2_A24_dir+` | FACTORIZATIONS SPENT | −8.51714189548e-08 | 0.0013722 | 0.0013736 | 1.5 | 1.9e-13 |
| pair-to-time, A24 | `R1_A24_time+` | CAP SPENT | −3.15963677018e-05 | 0.50957 | 0.50957 | 1.3986 | 5.2e-09 |
| pair-to-time, A24 | `R1_A24_time+_n7577` | CAP SPENT | −3.13256666053e-05 | 0.5052 | 0.50521 | 1.3982 | 5.7e-09 |
| pair-to-time, A24 | `R1_A24_time+_n0` | CAP SPENT | −3.10343400027e-05 | 0.50051 | 0.50051 | 1.3981 | 6.2e-09 |
| pair-to-time, A24 | `R2_A24_time+` | CAP SPENT | −3.29195265157e-05 | 0.53091 | 0.53091 | 1.4215 | 5.2e-09 |

**R2's two ends as the files give them.** Both first phases stopped at the evaluation cap. The pair-to-director run then took no step (none of its 12 trial factorizations succeeded). The pair-to-time run's first trial step read a change of about 1.17e+05 in the energy's units with q about −1.07e+08 and was rejected; its trust region then fell to the largest fall of any run, with (F4) at 0.66 of its bar at its stop and (F5) at 6.5e-05 (§ 4's facts):

| Kick | L-BFGS-B Evaluations | Its Stop | Below The Line / E_line After It | The Trust Region's First Step | End | Drop / E_line At The Stop | (F4) Ratio At The Stop | Mean Number | Count Below -1e-5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pair-to-director | 10001 (9731 iterations) | STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT | 0.00137 | no step: none of the 12 trial factorizations succeeded | FACTORIZATIONS SPENT after 0 steps | 0.00137 | 3.5e-11 | 1.5 | 9420 |
| pair-to-time | 10001 (9726 iterations) | STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT | 0.00234 | shift 8.32e+05, lowest value of the completion −7.7e+05, q −1.07e+08, rejected | CAP SPENT after 100 steps | 0.531 | 0.66 | 1.42 | 598 |

**The runs with n = 0** stayed in their sectors (the sector column of § 4) and ended at the cap like the others, with no sector reading of an end. **The second seed and the second sign** fell by the amounts the table above prints, beside the first seed's and the + sign's.

The ordering of the falls across the rungs and, as a print, M5.74's stops of the same kicks on more angles (its findings § 8b):

| Kick | The Rungs By Fall, Largest First |
| --- | --- |
| pair-to-director | A24, B24, A48, A36 |
| pair-to-time | A24, B24, A36, A48 |

| M5.74's Stop | Angles | Its (E1) Change From The Line / E_line |
| --- | --- | --- |
| A24, dir | 24, 48, 96 | −8.33e-06, 3.669e-05, 3.669e-05 |
| A24, time | 24, 48, 96 | −1.809e-05, 0.0001624, 0.0001624 |
| B24, dir | 24, 48, 96 | −1.637e-06, −1.112e-06, −1.112e-06 |
| B24, time | 24, 48, 96 | −1.853e-06, −2.644e-07, −2.644e-07 |
| A48, dir | 48, 96, 192 | −1.246e-05, 0.000133, 0.000133 |
| A48, time | 48, 96, 192 | −1.925e-05, 0.0003056, 0.0003056 |

## 10. The author's dated statements

The registered expectation (2026-12-14): "the 3/2 kick lowers the energy, and the endpoint splits the spectator pair, with the two signs of the kick (or the two spectator choices) reaching mirror-equivalent endpoints of equal energy". The dated opinion (2026-12-15): "we now expect DIFFERENT, with the director-like choice (vacuum 1, nearer the pair) falling further". The expectation of 2026-12-16: "with the commutator quartic alone, angular structure that commutes with the radial change costs nothing, so a fall into the finest numbers the rung carries is expected". By the plan's tables (§ 7 and the section on the answers of 2026-12-16), with the energy, end and choices words NOT DECIDED, NOT CONVERGED and NOT DECIDED, and the ladder's outcome NOT DECIDED:

| Statement | As words.json Gives It |
| --- | --- |
| the registered expectation (2026-12-14) | no statement either way |
| the dated opinion (2026-12-15) | no statement either way |
| the expectation of 2026-12-16, pair-to-director kick | no statement |
| the expectation of 2026-12-16, pair-to-time kick | no statement |

The author's statement of 2026-12-18, as the plan records it (the section "The author's answers of 2026-12-18 (UTC)"): "Agreed, and the unpriced directions can be named exactly. The commutator $`[\partial_i Q, \partial_j Q]`$ vanishes identically when all gradients commute: on every texture that depends on one coordinate only (walls), and on every texture whose twisting shares one axis, so that $`\partial_i Q = \partial_i \varphi \ [J, Q]`$ for one generator $`J`$. That second case includes a line's cross-section winding about the line. There the quartic is zero, and that is where the kick can fall (S)." The plan: "It sits beside the expectation of 2026-12-16 and carries no word."

## 11. How the code was read before the run, and the two reads

The code was read before anything ran on the stored line by a second and a third reader, each with tests of its own on toys and synthetic records, and by a fourth reader after the fixes. The counts of points, by severity, and how the 28 points of the first two readings became the 25 fixed items:

| Reading | Blocker | Major | Minor | Points |
| --- | --- | --- | --- | --- |
| first, by a second reader with tests of its own, before anything ran on the stored line (sections 1 to 4 and the controls C-1 to C-5, C-11 to C-14) | 1 | 2 | 9 | 12 |
| second, by a third reader with tests of its own, before anything ran on the stored line (sections 5 to 9 and the controls C-6 to C-10) | 3 | 7 | 6 | 16 |
| third, by a fourth reader, after the fixes: its table marks 20 of the 25 fixed items closed and 5 in part, and it raised 10 points of its own | 1 | 5 | 4 | 10 |

The first two readings listed 12 and 16 points, 28 in all; overlapping points were merged into 26 numbered items for the fixes, of which 25 were fixed and one (the cut order read literally at three times the measured costs) needed no change; the third reading checked those 25 items and raised 10 points, all fixed; two edits of the words followed, then the gate's fix at the first launch.

What the readings changed, as the run's log lists the fixes (a reading of the plan beside a fix is the deviation named):

| # | Found By | Fix |
| --- | --- | --- |
| 1 | first and second readings | a stop inside the round-off rule's Newton steps saved the start of those steps: the current state saved, a resume equal to the bit |
| 2 | first and second readings | records of another frozen set could be reused: every record carries the identity, another is refused, the freeze refuses a filled record folder |
| 3 | first and second readings | a flag at the inner cut on every rung still gave FALLS and SPLITS: either flag at the grid's limits excludes A MINIMUM ON THE LADDER (D-21) |
| 4 | first and second readings | the memory rule under-counted: at most four banded arrays held, counted on toys |
| 5 | first and second readings | the three-tries rule could not run: a tries log outside the reads, a retry mode |
| 6 | first and second readings | a code fault and ENERGY ROSE told apart (D-13); C-10's second listing on every exit |
| 7 | first and second readings | a lock against a second driver |
| 8 | first and second readings | a C-7 miss withheld no word: it withholds every word resting on an endpoint (D-12) |
| 9 | first and second readings | a control met only when its failing input fails (D-29) |
| 10 | first and second readings | C-5 (iv) scored by M5.74's mirror bar |
| 11 | first and second readings | each control record carries the plan's Already Read text |
| 12 | first and second readings | the inputs run before the freeze at a control's own input listed (D-33) |
| 13 | first and second readings | the round-off threshold read strictly (D-4) |
| 14 | first and second readings | the radius bound read from the run's first radius, the radius printed (D-22) |
| 15 | first and second readings | the lowest value at a shallow saddle bisected to three digits (D-23) |
| 16 | first and second readings | a sector's own minimum read again over all entries (D-24) |
| 17 | first and second readings | the last state that met a missed check kept (D-14) |
| 18 | first and second readings | MOVES and the runs it needs (D-25) |
| 19 | first and second readings | the second seed and the flags carried into the sentences (D-26) |
| 20 | first and second readings | C-13's start S (D-27) |
| 21 | first and second readings | a missing reading makes a clause not met, never a crash |
| 22 | first and second readings | C-6's record of iterates across resumes |
| 23 | first and second readings | the serial process honors the wall cap (D-32) |
| 24 | first and second readings | C-8's constructed blocks in section 9's order (D-31) |
| 25 | first and second readings | a solve on a missing factor raises |
| 26 | third reading | C-10's second listing could be stale: retaken at every exit (D-30) |
| 27 | third reading | the retry refuses a change outside the control's own code (D-28) |
| 28 | third reading | ENERGY ROSE read on every run of a kick (D-34) |
| 29 | third reading | four banded arrays also in the sector's re-read (D-36) |
| 30 | third reading | one more input run before the freeze at a control's own input listed, C-9 (g) (D-33) |
| 31 | third reading | C-10's failing input through the record's own listing function (D-37) |
| 32 | third reading | a decrement not committed twice after a stop in the sector's grading |
| 33 | third reading | a lock per item |
| 34 | third reading | a value that is not finite is a code fault (D-35) |
| 35 | third reading | D-12 states what stands under a C-7 miss |
| 36 | a last read of the words | the end's rule 3 (R1 and R2 apart) read before its rule 6 (MOVES) |
| 37 | a last read of the words | abs(E_line) in every bar of section 7 |
| 38 | the launcher's gate, at the first launch | an empty list of misses read as "the vector not recomputed": the fallback only where the record or its list is absent; a missing A_ps not read as decayed |

**The first launch: a deviation.** The first launch (identity `ed772a2424b0f8d59cda8e375021536b1f5d71421b9448e7da78ea03e932c2de`) ran its serial part, every control met at its first try and every carry met, and stopped with CHECKS_NOT_MET naming C-6: the gate that decides whether a run starts read an empty list of a vector's misses as "the vector not recomputed", so C-6's failing input and every run of the pool would have been written NOT RUN. No run of the pool started and C-6's failing input never ran. The plan's § 9 keeps M5.74 § 8's run rules; the row "a code fault" reads whole: "an exception, or a value that is not finite where a finite one is required: a guard is written that changes no arithmetic of an evaluation that did not raise, and the run repeats from the start; both reads are kept; the record is the second read when every number the first completed is identical in the second, the first otherwise, with the differences listed". The launcher's defect raised no exception and gave no value that was not finite; it wrote CHECKS_NOT_MET. No rule of the plan covers a defect of the launcher. A decision of the run took that row as the nearest written rule and repeated the read from the start under the identity `3800ee5be2d4e9d141f5bd4bf0e1e0e38a4996f8c29200c5b254c269093d68b0`, with the first read kept whole and compared (D-38). The two frozen sets differ in `m5_75_run.py` only, in nine hunks, which hold more than the gate:

| Hunk | Where | What |
| --- | --- | --- |
| 1 | not_run_reason | the gate's fallback only where a vector's record or its list of misses is absent |
| 2 | words | a missing pair-to-spectator amplitude no longer read as decayed in the end word's sentence of SPLITS THE SPECTATOR PAIR (no endpoint was reached, so no word of the record went through it) |
| 3, 4 | run_control | the tries of a read repeated from the start not counted; the try number written accordingly |
| 5 | the driver | the misses counted for CHECKS_NOT_MET leave out the repeated read's tries |
| 6 | selftest_fixes_launcher | a test case: a repeated read is not a try |
| 7, 8, 9 | selftest_gate | a new selftest part on the gate, the pool's schedule and the missing amplitude, and its entry in the list of parts |

None of the hunks touches the arithmetic of a control, a carry or a run, and no word of the record went through the changed reading of the amplitude (no endpoint was reached). The comparison of every control record, the four carries and the cut record of the two reads:

| Files Compared | Differences | Each | Timing Unit's Wall Times Differ | Projection Differs | Timing Unit's Counts And Sizes Equal |
| --- | --- | --- | --- | --- | --- |
| 18 | 1 | controls/C-6.json: present in one read only | yes | yes | yes |

Every control record and carry is identical between the two reads apart from the record of C-6's failing input, which never ran in the first. The timing unit's wall times, and the projection computed from them, differ between the two reads; no value of either is printed. The record is the second read.

**The checks of the record**, made by this reader on the result files; each a fact, none decides a word:

| Check | Holds | Detail |
| --- | --- | --- |
| every record under items/ carries the frozen identity | yes | 1 identity |
| the identity is the sha256 over the sorted per-file sha256 lines | yes |  |
| the tracked scripts equal their frozen copies | yes |  |
| the driver log's word of every run equals its result | yes | 18 ends logged |
| the energy trail of every run is one chain (each step starts where the last ended, the last is E_end), and every (F4) check's value on 3N angles equals the energy after its step | yes | 3043 checks;  |
| O8 at step 300 equals O8 at the stop on every R1 run | yes |  |
| the counts at the three shifts are ordered | yes |  |
| words.json's falls equal the results' Phi | yes |  |
| words.json's field o11.drops holds Delta at the stop (the change from the line, negative below it), which is -D of (F7); the results' field D holds D | yes | sign convention of the field name, a fact of the record |
| every control of words.json equals its control file | yes |  |
| C-6 read again from the result files: every iterate hash of the - sign equals the director-flipped hash of the + sign's, and the energies at the stops are equal | yes | 519 iterates per sign |
| every control has one try under the record's identity, met | yes | 13 entries (C-7 is read after the pool) |
| C-10's listings hold the same files and digest | yes | 15787 files, 3 listings |
| the stored sections at the stop equal this reader's own reading of the stored stop field | yes | largest difference 1.8e-15 |
| the clauses words.json names missed for the pair-to-director kick read so on the result files' numbers | yes |  |
| the end word of the pair-to-director kick follows from its runs' stops | yes | NOT CONVERGED |
| the clauses words.json names missed for the pair-to-time kick read so on the result files' numbers | yes |  |
| the end word of the pair-to-time kick follows from its runs' stops | yes | NOT CONVERGED |

## 12. Deviations and readings

Each with the plan's sentence it concerns, as the run's log has them after the fixes, with four rows the log did not number (E-2 to E-5), the direction of each against the plan's words, and what rests on it:

| # | Kind | The Plan's Sentence | The Reading Taken | Against The Plan's Words | A Control's Met Or A Word Rests On It |
| --- | --- | --- | --- | --- | --- |
| D-1 | reading | the rules of the run: the task pages of M5.70 and M5.73, amendment 2 and both findings pages read in full before the code | they were not read in full; they were consulted through M5.74's plan and findings, which cite every unchanged item, and through the scripts of record. A reader should check the carry against M5.70's section IV and M5.73's B (iii) directly | laxer | none |
| D-2 | form | Research body: "importing M5.74's m5_74_kick.py and the scripts it imports unchanged" | M5.74's C-3, C-8, C-9 (a) to (e), its chain problem, its toy fields of C-2 and C-4 and its pool helpers live in m5_74_run.py and were imported from there unchanged, through the task before's run script | neutral | none |
| D-3 | reading | section 4: "onto the radius by Newton's iteration on 1/\|\|s\|\|_M - 1/r" | no tolerance is named; the iteration ends when abs(\|\|s\|\|_M - r) <= 0.1 r or the 12 trials are spent, a step left outside the radius is scaled onto it; "at the boundary" read as \|\|s\|\|_M >= 0.9 r; bisection uses every remaining trial | laxer: a tolerance the plan does not name | none |
| D-4 | reading | section 4: "when the model's predicted decrease is below 10^3 rho ... q is no longer read"; C-5 (i)'s failing input: "the run stays at y = 0 for its 300 steps" | the strict reading of "below"; where the predicted decrease is not positive and the round-off rule does not apply (rho = 0), the step is rejected and the radius quartered. C-5's failing input stayed at y = 0 to its cap. On the record rho is positive | neutral: the plan's word read strictly | C-5's met |
| D-5 | reading | C-5: its metric M is not stated | C-13's: the Hessian at the start shifted one above its lowest value (for the wells M = I); the chains with G = h, nu_0 = 1e-6, w from the generator seeded 7578 | neutral | C-5's met |
| D-6 | reading | C-13: nu_0 and w for the ring are not stated | nu_0 = 1e-6, w from 7578; the ring's integral read as the mean over the angles; G = 1/N per sample; S's size 1e-6 read as its root mean square; T3 a sine series; rho the sum over terms of the mean absolute per-sample term | neutral | C-13's met |
| D-7 | reading | C-7's failing input: "the same start with the end test over all ten entries (derived)" | the full end test read at C-7's own end, where it must fail, with the count below -1e-5 printed; no separate run | laxer: C-7's failing input read at C-7's own end, not run as a run of its own as the task before ran it | C-7's met |
| D-8 | reading | C-4's failing input: "the projection by the interpolation on N in place of 3N angles" | the Hessian projected from N angles against the differences of the (F1) gradient on 3N of part (a) | neutral | C-4's met |
| D-9 | reading | C-8: "M5.74's C-8, unchanged, at 24, 36 and 48 angles" | M5.74's function at the block sizes 234, 354, 474; met only with L5 met on all four resolutions | stricter | C-8's met |
| D-10 | reading | C-9 (e) | M5.74's (e) runs M5.74's word rule; this plan's rule on the two choices is read on the same planted pair as (e') beside it; both must read DIFFERENT | stricter | C-9's met |
| D-11 | reading | R2's trust region: "it starts at a tenth of \|\|x_start - x_line\|\|_M" | its start radius from R2's own last iterate; every fall counted from the run's own start, not the trust region's | neutral | none |
| D-12 | reading | C-7 guards "the end test's return" | C-7 not met withholds every word that rests on an endpoint; MOVES TO THE GRID'S LIMIT, FALLS ON EVERY RUNG, NOT CONVERGED and NOT DECIDED stand under it | stricter | the words resting on an endpoint (none given) |
| D-13 | reading | section 4's table: ENERGY ROSE "reads a code fault"; section 7, the energy, rule 2 | ENERGY ROSE is the run's recorded outcome and gives the word by rule 2; an exception or a value that is not finite is the code fault | neutral | none |
| D-14 | reading | section 4's table: "its last state that met the check is printed and enters no rule" | a miss at the end or stop of a route turns the run's word to SAMPLING NOT HELD or RADIAL SAMPLING NOT HELD, the route's word kept beside; the last state that met the check is the record's state, the state that missed saved beside | neutral | none |
| D-15 | form | the development tests | a toy chain replaces the stored line only under a test folder with a test switch set; cut.json may carry two test caps that the cut order never writes | neutral | none |
| D-16 | form | the toys' metric | shifted one above the toy's lowest value; the record's shift stays 10 | neutral | none |
| D-17 | reading | section 4, a sector's own minimum | read in both grades on the run's own sector; where H + sigma_b G fails over all entries and factorizes over the sector, the 30 Newton steps run on the sector | neutral | none |
| D-18 | reading | R2: "Cap 10000 evaluations" | scipy's L-BFGS-B checks its cap between line searches, so the first phase can pass 10000 evaluations by a line search's length; the count is printed | laxer: 10001 evaluations against a cap of 10000 | none |
| D-19 | form | (F2): "each element's three ring blocks are multiplied by the ring's interpolation matrix before the band is formed" | P^T B P formed term by term on the carried numbers; equal in exact arithmetic to the literal form, not to the bit (within 1.8e-15 of the largest entry on a toy) | neutral | none |
| D-20 | form | section 4: the counts at three shifts | the ring blocks cut from the band in place of a second assembly, held equal to the assembled blocks on a toy | neutral | none |
| D-21 | reading | section 4's table keeps "REACHES THE WALL, AT THE INNER CUT (M5.74 section 4, unchanged)"; section 7, the end, rule 7 | either flag at the grid's limits on any rung means the ladder's outcome is not A MINIMUM ON THE LADDER | stricter | the ladder's outcome (not reached) |
| D-22 | reading | section 4: "if it reaches 10^4 times its start first" | the start is the run's first radius; the radius printed at every step | neutral | none |
| D-23 | reading | section 4: "the lowest value and its predicted decrease printed" | the least shift at which H + mu G factorizes, bisected to three digits, printed with its bracket | neutral | none |
| D-24 | reading | section 4: a sector's own minimum | after the sector's Newton steps the kept state is read again over all ten entries; a grade met there is an endpoint | neutral | none |
| D-25 | reading | section 5: MOVES reads A24, A36 and A48; "B24 enters the first outcome and is printed beside the second" | a sampling miss on B24 or on R2 does not withhold MOVES TO THE GRID'S LIMIT or FALLS ON EVERY RUNG; for the sampling misses only | laxer | MOVES TO THE GRID'S LIMIT, FALLS ON EVERY RUNG (not reached) |
| D-26 | reading | M5.74 section 6, the second seed | where a second-seed run reached no endpoint, or another endpoint, the word on the two choices reads NOT DECIDED with its reason; the qualifier and the flags carried into the sentences | stricter | none |
| D-27 | reading | C-13: S, "equal content at every carried number" | each number as cos(m phi + theta_m), the constant term with the same content, its sign from the drawn phase, scaled to the root mean square 1e-6 | neutral | C-13's met |
| D-28 | reading | section 8: "between tries only a defect of the control's own script may change" | a tries log outside every read; a retry compares every top-level definition of the twelve frozen files and refuses a change outside the control's own code; none was taken | stricter | none |
| D-29 | reading | section 8, the controls | a control is met only when its known answer is met and its failing input fails; C-12's and C-14's failing inputs run through the record's own check functions | stricter | every control's met |
| D-30 | reading | M5.74 section 8, the scripts and stored files | every record carries the frozen identity, a record of another is refused; C-10's second listing taken at every exit of the driver, the final process reading the one taken after the pool | stricter | none |
| D-31 | reading | section 9's order | C-8's constructed blocks ran before the carries, its L5 part read after them | neutral | none |
| D-32 | reading | the wall cap | the serial process honors it before each of its parts | stricter | none |
| D-33 | reading | section 8: "no control is run on its own input before the freeze" | six inputs ran at a control's own input before the freeze (listed in section 7 of these findings), each recorded with its reading | neutral: a disclosure | none |
| D-34 | reading | section 7, the energy, rule 2: "ENERGY ROSE", with no limit to the runs a word needs | ENERGY ROSE on any run started from a kick gives that kick's energy word NOT DECIDED; likewise the pre-test not MET on any resolution | stricter | the energy words (not reached) |
| D-35 | reading | M5.74 section 8, a code fault | a predicted decrease, an energy, a gradient, a decrement or a Hessian that is not finite is a code fault, never a rejected step | stricter | none |
| D-36 | form | section 9: "four banded arrays declared per run" | at most four banded arrays held also through the sector's Newton steps and the re-read | neutral | none |
| D-37 | form | C-10's failing input | the record's own listing function on a toy folder with one byte changed | stricter | C-10's met |
| D-38 | deviation | M5.74 section 8's row "a code fault", kept by section 9: "an exception, or a value that is not finite where a finite one is required: a guard is written that changes no arithmetic of an evaluation that did not raise, and the run repeats from the start; both reads are kept; the record is the second read when every number the first completed is identical in the second, the first otherwise, with the differences listed" | the defect of the launcher's gate raised no exception and gave no value that was not finite, and no rule of the plan covers a defect of the launcher; a decision of the run took this row as the nearest written rule: the gate fixed (with the other hunks of section 11's list), the first read kept whole, the read repeated from the start under a new identity, the two compared | outside the plan's rules: a deviation | the record is the second read |
| E-1 | reading | section 7, the end: "Each word is given by the first line of its list that applies"; rule 3 (R1 and R2 apart) stands before rule 6 (MOVES TO THE GRID'S LIMIT) | the rule that the routes end apart read before the rule of MOVES, as the list orders them; an edit made before the freeze, logged with the fixes and without a number of its own | neutral | none |
| E-2 | reading | section 8: "a control not met after three tries"; M5.74 section 8's code-fault row: "both reads are kept" | the tries of the first read, repeated from the start (D-38), are not counted: every serial control ran a counted first try under the second identity, its first-read entry kept in the tries log | laxer | the tries of every serial control |
| E-3 | reading | section 4: "when the model's predicted decrease is below 10^3 rho ... q is no longer read" | until the fixes before the freeze the code read "at most" (D-4's first form): C-5's failing input then ended SHALLOW SADDLE AT ROUND-OFF after 7 steps at y = 0 in place of staying there for its 300 steps; no record ran under that form | neutral: before the freeze | none |
| E-4 | omission | definition of done: "every readout of section 6 printed for every run"; M5.74's O2: "the radial profiles of the angle averages and of the largest deviation at each radius" | the radial profiles of O2 were dropped from every run's record (run_item's end_readouts) and are printed for no run | laxer | none |
| E-5 | record | section 8: a try is a reading of the control | C-6's tries entry (met, known answer met) was written at the start of the pool by the serial process, from its failing input alone, before the two signs had run; C-6's reading was made by the final process after the pool, where it was met | laxer: a record written before its reading | none |

A control's "met" rests on a reading for C-4 (D-8), C-5 (D-4 and D-5), C-7 (D-7), C-8 (D-9), C-9 (D-10), C-10 (D-37) and C-13 (D-6 and D-27). No word rests on any reading: the words read NOT DECIDED and NOT CONVERGED on the runs' stops alone.

## 13. Limits, not computed, the datasets

The plan's § 14, as written:

| Item | Why |
| --- | --- |
| the separable ansatz, the quadratic term on the minor block, the kinetic operator of record | [M5.76](m5_76_task_details.md) |
| a rung of 96 carrying angles; grids C, B′, C′ | the budget (§ 9); the ladder's words are limited to the rungs run |
| the s = $`10^{-1}`$ starts of M5.74 | the budget; the amplitude dependence is not read |
| an escalation of $`n_E`$ within the go after a missed check | a rule chosen after a reading; a missed check is an outcome (§ 1) |
| an endpoint's stability against bending and helical perturbations | the cross-section only (M5.74 § 1) |
| the time evolution, any kinetic term; a value of the continuum functional | a descent of the static functional |

Not computed besides, because no run reached an endpoint: the description across the resolutions (M5.74 § 6's bars), the comparisons by (E7) of R2, the second seed and the second sign, and every endpoint reading. Not stored: the radial profiles of O2. The cut order cut nothing (the cap stayed 300 on every rung, all 18 runs ran); the projection's units and sizes per resolution:

| Res. | Unknowns | Bandwidth | Banded Values | Sampled Nodes Per Evaluation | Timing Unit: Evaluations, Hessians, Factorizations |
| --- | --- | --- | --- | --- | --- |
| A24 | 175276 | 467 | 8.2e+07 | 54072 | 20, 2, 20 |
| A36 | 265156 | 707 | 1.88e+08 | 81108 | 20, 2, 20 |
| A48 | 355036 | 947 | 3.37e+08 | 108144 | 20, 2, 20 |
| B24 | 350776 | 467 | 1.64e+08 | 108072 | 20, 2, 20 |

**Scope**: 18 trust-region and L-BFGS-B descents of the discrete energy (F1), sampled on three times the carrying angles, at key H-2 of M5.70 and the wall 8, from the stored ½ line kicked along its pair-to-director and pair-to-time vectors at ν = 3/2 on A24, A36, A48 and B24, every one stopped at its cap or by its factorizations; it licenses NOT DECIDED and NOT CONVERGED as the plan's § 7 gives them and the energies at the stops as upper bounds of (F1) on each resolution, and does not license an endpoint, a spectator split, a fall into the grid's limit, the equality of the two spectator choices, a value of the continuum functional, or a dynamics.

**The datasets.** The run's files are local, under `research/checkpoints/m5_75/run/`: `items/` holds one JSON per control, carry and run, the words file, and per run the start and the state at the stop (`end.npz`), the saved route state and the sections; `carry/` holds the recomputed vectors; `read_1/` holds the first read whole. The summary's `datasets_sha256` lists every local array with its run and sha256. The run is regenerated from `research/scripts/` by `python3 -I -B m5_75_run.py --freeze --run DIR --mem-rule VALUES`, then `python3 -I -B DIR/scripts_frozen/m5_75_run.py --driver --run DIR` (the serial part, the pool of 18 runs and the final process, in that order), and the summary, the figures and this page's tables by `python3 -I -B m5_75_report.py --summary ../data/m5_75_summary.json --figures ../plots --tables OUT.md`.
