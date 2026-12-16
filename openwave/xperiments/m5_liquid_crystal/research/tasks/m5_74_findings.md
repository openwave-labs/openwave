# M5.74, findings: the kicked relaxation at 3/2, where the ½ line went along its negative direction

## 1. What this is

> The record of [M5.74](m5_74_task_details.md) under its plan (the TASK PLANNING section, §§ 1 to 13, with Amendment 1 of § 14 and its correction, § 15), run from one frozen set of scripts (identity `2094c34cf01e3184774158477f78d9c1597ad01dde4cdd8354d4f55451b66a45`, one read, every control met at its first try after the freeze). It displaced the stored ½ line of key H-2 of the [M5.70](m5_70_hessian_findings.md) Hessian read along its pair-to-director and pair-to-time vectors at ν = 3/2 and relaxed the static functional (E1). Every relaxation stopped at its damped cap with no endpoint: the endpoint words read NOT CONVERGED, the energy words and the word on the two spectator choices NOT DECIDED. The words rest on three readings stated in § 3, among them C-9 (d), whose bar was changed after a reading that missed it (§ 15 of the plan): under the bar as first written both endpoint words would have read NOT DECIDED. A read made after the words (§ 8b) evaluated the same stored states on more angles: at 10 of the 17 stops the energy that lay below the line on the run's own number of angles lay above it on twice and four times as many. Summary: [`m5_74_summary.json`](../data/m5_74_summary.json). Scripts: [`m5_74_kick.py`](../scripts/m5_74_kick.py) (the functional, the Hessian, the paths, the readers, the words, C-10), [`m5_74_run.py`](../scripts/m5_74_run.py) (C-1 to C-9, the launcher), both importing [`m5_70_hessian.py`](../scripts/m5_70_hessian.py), [`m5_70_regular.py`](../scripts/m5_70_regular.py), [`m5_70_radial.py`](../scripts/m5_70_radial.py), [`m5_68_radial.py`](../scripts/m5_68_radial.py) and [`m5_73_checks.py`](../scripts/m5_73_checks.py) unchanged; [`m5_74_report.py`](../scripts/m5_74_report.py) (a reader written after the words, outside the frozen set, sha256 `ba31adfdeb28b934219c9b66b9d44f1cbe64699be4da7ce5f362b41da5ed29dc`: the summary, the figures, this page's tables); [`m5_74_angles.py`](../scripts/m5_74_angles.py) (the read of § 8b, written after the words, outside the frozen set, sha256 `9b6269c432570ca5cf87e95ca78a64f93007a07254ec34be7ae37279219b7797`). The records of M5.70 and M5.73 were not changed by this task (C-10).

## 2. The object, the functional and the method

**The object.** Key H-2 of the read (reading A2, $`K_\lambda / \sqrt{\kappa H}`$ = 0.051, δ = 0.03, ε = δ/10, the wall 8), its stored continued ½ line $`M = U(\varphi/2) \tilde M(\rho) U(\varphi/2)^{\mathsf T}`$, uniform along its axis, carried to the co-rotating polar grid on the read's radial grids at three resolutions: A24 (grid A, 751 radial nodes, 24 angles), B24 (grid B, twice the radial density), A48 (grid A, 48 angles). The angular derivative is $`D_\varphi \tilde M = \partial_\varphi \tilde M + \tfrac{1}{2} [J, \tilde M]`$, spectral in angle (periodic entries at integer numbers, the Nyquist number held at zero; antiperiodic entries at half-integer numbers). The wall ring is held at the line's values; the axis node carries one constant lab matrix.

**The functional (E1),** per unit length, with the read's six Gauss points $`t_q`$, weights $`W_q`$, elements $`L_k`$, $`d = (0, \delta, 1, g)`$, κ = H = 1, g = 3:

```math
E_{\mathrm{PG}} = \sum_{k, q, j} W_q L_k \rho_{kq} \frac{2\pi}{N_\varphi} \left[ \kappa \left\lVert \left[ A_{kj} , \frac{B_{kqj}}{\rho_{kq}} \right] \right\rVert_F^2 + K_\lambda F_{A2} \left( \tilde M_{kqj} ; A_{kj}, \frac{B_{kqj}}{\rho_{kq}} \right) + H \sum_a \left( \lambda_{(a)} (\tilde M_{kqj}) - d_{(a)} \right)^2 \right] \qquad (E1)
```

with $`\tilde M_{kqj} = (1 - t_q) \tilde M_{k,j} + t_q \tilde M_{k+1,j}`$, $`A_{kj} = (\tilde M_{k+1,j} - \tilde M_{k,j}) / L_k`$, $`B_{kqj} = (1 - t_q) (D_\varphi \tilde M)_{k,j} + t_q (D_\varphi \tilde M)_{k+1,j}`$, and $`F_{A2}`$ the regular term (18) of M5.70. The metric $`\mathsf G`$ is the lumped area weight times $`2\pi / N_\varphi`$ times the Frobenius weight of each entry.

**The kick (E3)** along a stored vector $`v = \mathrm{Re}[Z e^{i \nu \varphi}]`$, ν = 3/2, normalized to $`\lVert v \rVert_{\mathsf G} = 1`$, with $`\rho_*`$ the node of its largest entry and $`b(\rho_*)`$ the line's half-gap there:

```math
X_{\pm}(s) = X_{\mathrm{line}} \pm a(s) \ \mathrm{Re} \left[ Z e^{i \nu \varphi} \right] + n , \qquad a(s) = s \ \frac{b(\rho_*)}{\lVert Z(\rho_*) \rVert_\infty} , \qquad \lVert n \rVert_{\mathsf G} = 10^{-6} \ a(s) \qquad (E3)
```

where $`n`$ is one field of the continuum drawn from the generator seeded 7474 (7475 for the second seed), the same on every resolution, which puts $`10^{-6}`$ of the kick into the other spectator sector. **The pre-test (E4)** before any relaxation:

```math
R(a) = \frac{\Delta E(a) + \Delta E(-a)}{\mu_g \ a^2} , \qquad \Delta E(a) = E_{\mathrm{PG}} \left( X_{\mathrm{line}} + a \ \mathrm{Re} [ Z e^{i \nu \varphi} ] \right) - E_{\mathrm{PG}} (X_{\mathrm{line}}) \qquad (E4)
```

MET at two adjacent amplitudes with $`\lvert R - 1 \rvert \le 10^{-4}`$.

**The relaxation.** Path I, the record: the read's damped-Newton driver `continuation`, unchanged, on (E1) with the banded matrix of $`\mathsf H + \sigma_b \mathsf G`$, $`\sigma_b = 10^{-5}`$; a damped step with the Levenberg shift λ times the absolute diagonal while the banded factorization fails, then full Newton steps; caps 200 damped steps, 30 raises per damped step, 30 exact steps. The end test, the read's:

```math
\mathsf H + \sigma_b \mathsf G \succ 0 \quad \text{(the factorization succeeds)} , \qquad 0 \le \tfrac{1}{2} g^{\mathsf T} (\mathsf H + \sigma_b \mathsf G)^{-1} g \le 10^{-24} \ E
```

Path II, on A24 for the two record kicks: L-BFGS-B (memory 50) in $`y = L^{\mathsf T} (x - x_{\mathrm{line}})`$ with $`L L^{\mathsf T} = \mathsf H_{\mathrm{line}} + 10 \ \mathsf G`$, cap 15000 evaluations, then path I's driver with at most 30 damped and 30 exact steps. A descent of the static functional, not a time evolution: only the energies and the states at the ends are read.

**The readouts (E6), (E7).** Core averages over $`\rho \le \rho_{0.9}`$ (0.3791 on A and B); $`\lambda_{(3)}`$, $`\lambda_{(4)}`$ the two spectator eigenvalues (vacuum 1 and g):

```math
S_d = \left\langle \lambda_{(3)} - \lambda_{(3)}^{\mathrm{line}} \right\rangle_{\mathrm{core}} , \quad S_t = \left\langle \lambda_{(4)} - \lambda_{(4)}^{\mathrm{line}} \right\rangle_{\mathrm{core}} , \quad P_c = \max_{\mathrm{nodes}} \left\lvert \lambda_{(c)} - \lambda_{(c)}^{\mathrm{line}} \right\rvert , \quad \Sigma = \max \left( \lvert S_d \rvert , \lvert S_t \rvert , P_3 , P_4 \right) , \quad A_{\mathrm{ps}} = \frac{\lVert x_{\mathrm{anti}} \rVert_{\mathsf G}}{\lVert x_{\mathrm{anti}}^{\mathrm{start}} \rVert_{\mathsf G}} \qquad (E6)
```

```math
d(x, y) = \min_\alpha \frac{\lVert \mathcal R_\alpha x - y \rVert_{\mathsf G}}{\lVert y - x_{\mathrm{line}} \rVert_{\mathsf G}} \qquad (E7)
```

with α over two turns (Amendment 1). The sector reading $`A_{\mathrm{other}} = \lVert x_{\mathrm{other}} \rVert_{\mathsf G} / \lVert n_{\mathrm{other}} \rVert_{\mathsf G}`$: "stays in its sector" at most 10, "leaves its sector" above $`10^{3}`$. O1 is the drop $`\Delta E = E_{\mathrm{line}} - E_{\mathrm{end}}`$, summed per sample against the line. O6 holds the fractions of $`\lVert x - x_{\mathrm{line}} \rVert_{\mathsf G}^2`$ at the two top members of the kicks' own family (periodic 6 and 9, antiperiodic 15/2 and 21/2 on 24 angles; 18 and 21, 39/2 and 45/2 on 48) and at the two top numbers of each kind (periodic 11 and 10, antiperiodic 23/2 and 21/2 on 24 angles; 23 and 22, 47/2 and 45/2 on 48), and the rotation diagnostic $`\max_\alpha \lvert E(\mathcal R_\alpha x) - E(x) \rvert`$ over shifts of ⅛, ¼, ½ of a step. The flag AT THE ANGULAR LIMIT fired when one of the four fractions passes $`10^{-3}`$ or the rotation diagnostic passes $`10^{-2}`$ of the drop.

**The equation-to-code map.** Line anchors in the tracked scripts, which equal their frozen copies (the summary's consistency checks); `m5_74_report.py` and `m5_74_angles.py` were written after the words.

| Term Or Rule | Function | Line |
| --- | --- | --- |
| the grid, the holds, the axis map, the metric $`\mathsf G`$ | `PG` | [`m5_74_kick.py#L302`](../scripts/m5_74_kick.py#L302) |
| (E1) and its gradient | `PG.energy`, `PG._dens`; the read's `eig_dens` for $`F_{A2}`$ | [`#L417`](../scripts/m5_74_kick.py#L417), [`#L477`](../scripts/m5_74_kick.py#L477); [`m5_70_regular.py#L76`](../scripts/m5_70_regular.py#L76) |
| the spectral angular derivative | `fourier_D`, `fourier_D_anti` | [`m5_68_radial.py#L649`](../scripts/m5_68_radial.py#L649), [`#L657`](../scripts/m5_68_radial.py#L657) |
| the local Hessian at a general point | `_point_hessian`, `_riccati` | [`#L903`](../scripts/m5_74_kick.py#L903), [`#L730`](../scripts/m5_74_kick.py#L730) |
| the ring assembly, the count at three shifts | `assemble`, `count_rings`; the read's `_count` | [`#L1349`](../scripts/m5_74_kick.py#L1349), [`#L1437`](../scripts/m5_74_kick.py#L1437); [`m5_70_hessian.py#L920`](../scripts/m5_70_hessian.py#L920) |
| the carry, L1 to L5, the vectors | `carry`; the read's `inverse_vector`, `vector_content` | [`#L1579`](../scripts/m5_74_kick.py#L1579); [`m5_70_hessian.py#L1151`](../scripts/m5_70_hessian.py#L1151), [`#L1175`](../scripts/m5_70_hessian.py#L1175) |
| (E3), the common perturbation | `kick_field`, `amp_of`, `common_field` | [`#L1486`](../scripts/m5_74_kick.py#L1486), [`#L1493`](../scripts/m5_74_kick.py#L1493), [`#L1511`](../scripts/m5_74_kick.py#L1511) |
| (E4), its word, the second evaluation | `word_pretest`; M5.73's `lab_change` | [`#L1570`](../scripts/m5_74_kick.py#L1570); [`m5_73_checks.py#L347`](../scripts/m5_73_checks.py#L347) |
| path I: the read's driver in saved segments | `Evals`, `path_one`; the read's `continuation` | [`#L1705`](../scripts/m5_74_kick.py#L1705), [`#L1763`](../scripts/m5_74_kick.py#L1763); [`m5_70_hessian.py#L1486`](../scripts/m5_70_hessian.py#L1486) |
| path II | `path_two` | [`#L1954`](../scripts/m5_74_kick.py#L1954) |
| the energy at every step, ENERGY ROSE | `energy_trail` | [`#L1840`](../scripts/m5_74_kick.py#L1840) |
| a run of the pool; the prints at the stop | `run_item`, `endpoint_prints` | [`#L2148`](../scripts/m5_74_kick.py#L2148), [`#L2100`](../scripts/m5_74_kick.py#L2100) |
| C-7 and its failing input | `c7_run` | [`#L2229`](../scripts/m5_74_kick.py#L2229) |
| (E6), O2 to O6, the flags | `readouts`, `number_fractions`, `lab_energy` | [`#L2397`](../scripts/m5_74_kick.py#L2397), [`#L2289`](../scripts/m5_74_kick.py#L2289), [`#L2323`](../scripts/m5_74_kick.py#L2323) |
| (E7) | `dist_e7`, `_e7_scan` | [`#L2378`](../scripts/m5_74_kick.py#L2378), [`#L2349`](../scripts/m5_74_kick.py#L2349) |
| O7, the sections | `sections`, `read_runs` | [`#L2464`](../scripts/m5_74_kick.py#L2464), [`#L2688`](../scripts/m5_74_kick.py#L2688) |
| the words of § 6, the expectation | `words`, `agree`, `against_expectation` | [`#L2518`](../scripts/m5_74_kick.py#L2518), [`#L2485`](../scripts/m5_74_kick.py#L2485), [`#L2654`](../scripts/m5_74_kick.py#L2654) |
| the prints, C-6 (a) | `prints`, `c6a_read` | [`#L2731`](../scripts/m5_74_kick.py#L2731), [`#L2806`](../scripts/m5_74_kick.py#L2806) |
| C-10 | `control_C10` | [`#L3072`](../scripts/m5_74_kick.py#L3072) |
| C-1 to C-5, C-8, C-9; C-6 (a)'s failing input | `control_C1` to `control_C5`, `control_C8`, `control_C9`; `c6_failing` | [`m5_74_run.py#L130`](../scripts/m5_74_run.py#L130), [`#L148`](../scripts/m5_74_run.py#L148), [`#L219`](../scripts/m5_74_run.py#L219), [`#L266`](../scripts/m5_74_run.py#L266), [`#L346`](../scripts/m5_74_run.py#L346), [`#L437`](../scripts/m5_74_run.py#L437), [`#L468`](../scripts/m5_74_run.py#L468); [`#L911`](../scripts/m5_74_run.py#L911) |
| the serial process, the launcher | `serial`, `driver` | [`#L947`](../scripts/m5_74_run.py#L947), [`#L1219`](../scripts/m5_74_run.py#L1219) |
| this page's tables, the summary, the figures | `run_facts`, `consistency`, `summary`, `figures`, `tables` | [`m5_74_report.py#L247`](../scripts/m5_74_report.py#L247), [`#L175`](../scripts/m5_74_report.py#L175), [`#L309`](../scripts/m5_74_report.py#L309), [`#L374`](../scripts/m5_74_report.py#L374), [`#L482`](../scripts/m5_74_report.py#L482) |
| the read of § 8b, made after the words | `one` | [`m5_74_angles.py#L45`](../scripts/m5_74_angles.py#L45) |

## 3. The result in one table

| Item | Word (As The Words File Gives It) | Rests On |
| --- | --- | --- |
| the pair-to-director kick, the energy | NOT DECIDED | A24: no endpoint (NOT CONVERGED); B24: no endpoint (NOT CONVERGED); A48: no endpoint (NOT CONVERGED) |
| the pair-to-director kick, the endpoint | NOT CONVERGED | the same three runs, each stopped at its 200 damped steps (§ 4); the carries met (§ 7); every control met at its first try after the freeze (§ 6); the three readings below |
| the pair-to-time kick, the energy | NOT DECIDED | A24: no endpoint (NOT CONVERGED); B24: no endpoint (NOT CONVERGED); A48: no endpoint (NOT CONVERGED) |
| the pair-to-time kick, the endpoint | NOT CONVERGED | the same three runs, each stopped at its 200 damped steps (§ 4); the three readings below |
| the two spectator choices | NOT DECIDED | "a kick does not read FALLS" |

What each word licenses, in the plan's words. NOT CONVERGED: "no endpoint on some resolution (§ 4); the energies at the stops printed as upper bounds"; the state at the stop was saved and its readouts were printed "at the stop", with no endpoint word. NOT DECIDED, for the energy and for the two spectator choices: "nothing". So no statement is made on the endpoint of either kick (its spectator split, its pair-to-spectator residual, which axis it picks), on whether the kick lowers the energy to a local minimum within the band, or on whether the two spectator choices end at equal or different drops. The energy at a stop is an upper bound of (E1) on that resolution on the lowest energy reachable from the start, with no endpoint word; § 4 prints it for every run. At 10 of the 17 stops the same stored field evaluated on twice and four times as many angles lay above the line (§ 8b), so there the energy on the run's own grid cannot be read as an upper bound for the field the samples represent.

**The readings on which the two NOT CONVERGED words rest.** Three, each with its other reading (§ 11, rows 9, 18 and 19):

| Reading | Direction | Under The Other Reading |
| --- | --- | --- |
| § 6 gives NOT RESOLVED IN THE GRID also for "the flag AT THE ANGULAR LIMIT ... on one" resolution; the code read the flags only where every resolution had an endpoint, so NOT CONVERGED came first. Every stop with the common perturbation carried that flag on all three resolutions | neither | both endpoint words NOT RESOLVED IN THE GRID |
| C-9 (d) was met under the bar of § 14, which was set after a reading that missed the bar as first written (§ 15 of the plan) | laxer | C-9 not met; it guards every word, so both endpoint words NOT DECIDED ("a guarding control not met") in place of NOT CONVERGED; § 7 of the plan lets no bar change between tries |
| C-6 (a) was read on the iterates up to the stops and on the energies at the stops, the runs having no ends, with a signed zero read as zero | laxer | C-6 (a) not met; it guards every word, so every word NOT DECIDED |

Against the author's registered expectation and the dated opinion, every one of these alternatives reads as the words do: "no statement either way" (§ 9).

## 4. How each descent ended

Every one of the 17 kicked runs ended NOT CONVERGED with the driver's reason that no positive definite Hessian was reached within the damped cap; no exact step ran in any run, so the exact cap (30) was never approached. The raises per damped step were not stored; the cap was 30, and the largest λ of a kept step is printed. Steps against the caps, the drop at the stop on the run's own grid, the gradient's largest entry over the largest term-wise contribution, the counts of values below the three shifts (the line's own count L5 at $`-10^{-5}`$ on the same grid in brackets), the shift parameter λ of the last kept damped step and the quotient of the rotation generator (§ 4 of the plan):

| Run | Res. | Kick | s | Seed | Path | Reason | Steps Against Caps | Drop At The Stop / $`E_{\mathrm{line}}`$ | Gradient Ratio | Counts At $`-10^{-6}, -10^{-5}, -10^{-4}`$ (The Line's L5) | λ, Last Step | Rotation Quotient |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `I_A48_dir+_s2` | A48 | pair-to-director + | 1e-2 | 7474 | I | NOT CONVERGED: no positive definite Hessian reached (the damped phase spent its 200 steps) | 200/200 damped (raises: cap 30 per step, λ at most 1), 0/30 exact, 437 evaluations | 1.25e-05 | 0.0184 | 1871, 1226, 1006 (184) | 0.1 | 1.31 |
| `I_A48_time+_s2` | A48 | pair-to-time + | 1e-2 | 7474 | I | NOT CONVERGED: no positive definite Hessian reached (the damped phase spent its 200 steps) | 200/200 damped (raises: cap 30 per step, λ at most 1), 0/30 exact, 430 evaluations | 1.92e-05 | 0.056 | 1945, 1374, 1140 (184) | 1 | 3.28 |
| `I_A48_dir-_s2` | A48 | pair-to-director − | 1e-2 | 7474 | I | NOT CONVERGED: no positive definite Hessian reached (the damped phase spent its 200 steps) | 200/200 damped (raises: cap 30 per step, λ at most 10), 0/30 exact, 436 evaluations | 1.76e-05 | 0.302 | 2453, 1936, 1241 (184) | 1 | 2.17 |
| `I_B24_dir+_s2` | B24 | pair-to-director + | 1e-2 | 7474 | I | NOT CONVERGED: no positive definite Hessian reached (the damped phase spent its 200 steps) | 200/200 damped (raises: cap 30 per step, λ at most 1), 0/30 exact, 432 evaluations | 1.64e-06 | 0.0384 | 2132, 2106, 1983 (88) | 0.1 | 0.0119 |
| `I_B24_time+_s2` | B24 | pair-to-time + | 1e-2 | 7474 | I | NOT CONVERGED: no positive definite Hessian reached (the damped phase spent its 200 steps) | 200/200 damped (raises: cap 30 per step, λ at most 1), 0/30 exact, 431 evaluations | 1.85e-06 | 0.012 | 2015, 1997, 1929 (88) | 0.1 | 0.0265 |
| `I_B24_dir-_s2` | B24 | pair-to-director − | 1e-2 | 7474 | I | NOT CONVERGED: no positive definite Hessian reached (the damped phase spent its 200 steps) | 200/200 damped (raises: cap 30 per step, λ at most 1), 0/30 exact, 432 evaluations | 1.64e-06 | 0.0382 | 2132, 2106, 1983 (88) | 0.1 | 0.0119 |
| `I_A24_dir+_s2` | A24 | pair-to-director + | 1e-2 | 7474 | I | NOT CONVERGED: no positive definite Hessian reached (the damped phase spent its 200 steps) | 200/200 damped (raises: cap 30 per step, λ at most 1), 0/30 exact, 426 evaluations | 8.33e-06 | 0.0155 | 460, 453, 449 (88) | 0.1 | 0.304 |
| `I_A24_time+_s2` | A24 | pair-to-time + | 1e-2 | 7474 | I | NOT CONVERGED: no positive definite Hessian reached (the damped phase spent its 200 steps) | 200/200 damped (raises: cap 30 per step, λ at most 1), 0/30 exact, 432 evaluations | 1.81e-05 | 0.015 | 1119, 834, 593 (88) | 0.01 | 0.649 |
| `I_A24_dir-_s2` | A24 | pair-to-director − | 1e-2 | 7474 | I | NOT CONVERGED: no positive definite Hessian reached (the damped phase spent its 200 steps) | 200/200 damped (raises: cap 30 per step, λ at most 1), 0/30 exact, 426 evaluations | 3.03e-05 | 0.0739 | 1365, 1174, 935 (88) | 1 | 0.425 |
| `I_A24_dir+_s2_n0` | A24 | pair-to-director + | 1e-2 | none (n = 0) | I | NOT CONVERGED: no positive definite Hessian reached (the damped phase spent its 200 steps) | 200/200 damped (raises: cap 30 per step, λ at most 1), 0/30 exact, 420 evaluations | 1.8e-06 | 0.00116 | 1389, 1229, 1015 (88) | 1 | −5.4 |
| `I_A24_dir-_s2_n0` | A24 | pair-to-director − | 1e-2 | none (n = 0) | I | NOT CONVERGED: no positive definite Hessian reached (the damped phase spent its 200 steps) | 200/200 damped (raises: cap 30 per step, λ at most 1), 0/30 exact, 420 evaluations | 1.8e-06 | 0.00116 | 1389, 1229, 1015 (88) | 1 | −5.4 |
| `I_A24_dir+_s2_n7475` | A24 | pair-to-director + | 1e-2 | 7475 | I | NOT CONVERGED: no positive definite Hessian reached (the damped phase spent its 200 steps) | 200/200 damped (raises: cap 30 per step, λ at most 10), 0/30 exact, 435 evaluations | 8.29e-06 | 0.013 | 497, 493, 487 (88) | 0.1 | 0.304 |
| `I_A24_time+_s2_n7475` | A24 | pair-to-time + | 1e-2 | 7475 | I | NOT CONVERGED: no positive definite Hessian reached (the damped phase spent its 200 steps) | 200/200 damped (raises: cap 30 per step, λ at most 1), 0/30 exact, 428 evaluations | 1.3e-05 | 0.00475 | 974, 726, 535 (88) | 0.1 | 0.446 |
| `I_A24_dir+_s1` | A24 | pair-to-director + | 1e-1 | 7474 | I | NOT CONVERGED: no positive definite Hessian reached (the damped phase spent its 200 steps) | 200/200 damped (raises: cap 30 per step, λ at most 1), 0/30 exact, 428 evaluations | 0.00109 | 0.0522 | 1469, 1278, 1042 (88) | 1 | 5.04 |
| `I_A24_time+_s1` | A24 | pair-to-time + | 1e-1 | 7474 | I | NOT CONVERGED: no positive definite Hessian reached (the damped phase spent its 200 steps) | 200/200 damped (raises: cap 30 per step, λ at most 1), 0/30 exact, 430 evaluations | 0.00347 | 0.0408 | 1318, 1174, 1072 (88) | 0.1 | 0.608 |
| `II_A24_dir+_s2` | A24 | pair-to-director + | 1e-2 | 7474 | II | NOT CONVERGED: no positive definite Hessian reached (the damped phase spent its 30 steps) | L-BFGS-B 65/15000 evaluations (23 iterations); 30/30 damped (raises: cap 30 per step, λ at most 1), 0/30 exact, 63 evaluations | 0.00159 | 0.215 | 1390, 1373, 1355 (88) | 1 | 0.463 |
| `II_A24_time+_s2` | A24 | pair-to-time + | 1e-2 | 7474 | II | NOT CONVERGED: no positive definite Hessian reached (the damped phase spent its 30 steps) | L-BFGS-B 64/15000 evaluations (25 iterations); 30/30 damped (raises: cap 30 per step, λ at most 1), 0/30 exact, 63 evaluations | 0.0016 | 0.202 | 1476, 1456, 1437 (88) | 1 | 0.53 |

The A48 count of the line, 184, is the printed L5 of that resolution (the numbers above 23/2 were not read at plan time); the shift parameter the driver carried into the next step was a tenth of the last kept value (the summary holds both and λ at every step). Path II's L-BFGS-B part ended on scipy's test "CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH"; with ftol = 0 that test fires when an iteration lowered the objective by nothing, which happened after 23 and 25 iterations, far inside the cap of 15000 evaluations.

What the files show about the state at the stop, per run: the start's distance below the line; the change of the energy from the line at the stop by (E1) on the run's own N angles and by M5.73's lab-frame density on 96 lab angles (O6), each over $`E_{\mathrm{line}}`$; the size of the change from the line over the kick's norm $`a`$; its share at the two top periodic numbers; the energy changes of the last steps; the sector reading, the pair-to-spectator residual, the largest of O6's four number fractions with where it sat, and the rotation diagnostic beside the drop:

| Run | Start Below The Line / $`E_{\mathrm{line}}`$ | (E1) Change At The Stop, N Angles / $`E_{\mathrm{line}}`$ | Lab-Frame Change At The Stop / $`E_{\mathrm{line}}`$ | $`\lVert x - x_{\mathrm{line}} \rVert_{\mathsf G} / a`$ | Share At The Top Two Periodic Numbers | Last Step's Change / $`E_{\mathrm{line}}`$ | Mean Of The Last 10 / $`E_{\mathrm{line}}`$ | Last 10 Steps / Drop | Each Of The Last 10 Lowered E | Steps That Rose | Sector ($`A_{\mathrm{other}}`$) | $`A_{\mathrm{ps}}`$ | Largest Number Fraction (Where) | Rotation Diagnostic | Over The Drop | Flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `I_A48_dir+_s2` | 1.43e-06 | −1.25e-05 | 0.000133 | 32.5 | 0.85 | −1.64e-07 | −2.09e-07 | 0.168 | yes | 0 | leaves its sector (5.46e+07) | 3.95 | 0.85 (top periodic) | 1.8e-08 | 23.4 | AT THE ANGULAR LIMIT |
| `I_A48_time+_s2` | 1.43e-06 | −1.92e-05 | 0.000306 | 39.5 | 0.423 | −8.59e-07 | −7.36e-07 | 0.382 | yes | 0 | leaves its sector (7.23e+07) | 4.23 | 0.423 (top periodic) | 4.03e-08 | 33.8 | AT THE ANGULAR LIMIT |
| `I_A48_dir-_s2` | 1.43e-06 | −1.76e-05 | 0.000273 | 37.7 | 0.673 | −3.4e-06 | −5.31e-07 | 0.301 | yes | 0 | leaves its sector (6.33e+07) | 10.4 | 0.673 (top periodic) | 3.6e-08 | 32.9 | AT THE ANGULAR LIMIT |
| `I_B24_dir+_s2` | 1.44e-06 | −1.64e-06 | −1.11e-06 | 20 | 0.99 | −3.03e-08 | −9.18e-09 | 0.0561 | yes | 0 | leaves its sector (3.37e+07) | 1.04 | 0.99 (top periodic) | 6.52e-11 | 0.642 | AT THE ANGULAR LIMIT |
| `I_B24_time+_s2` | 1.44e-06 | −1.85e-06 | −2.64e-07 | 23.5 | 0.989 | −3.04e-08 | −3.03e-08 | 0.163 | yes | 0 | leaves its sector (4.32e+07) | 1.05 | 0.989 (top periodic) | 1.97e-10 | 1.71 | AT THE ANGULAR LIMIT |
| `I_B24_dir-_s2` | 1.44e-06 | −1.64e-06 | −1.11e-06 | 20 | 0.99 | −3.02e-08 | −9.17e-09 | 0.056 | yes | 0 | leaves its sector (3.37e+07) | 1.04 | 0.99 (top periodic) | 6.52e-11 | 0.642 | AT THE ANGULAR LIMIT |
| `I_A24_dir+_s2` | 1.43e-06 | −8.33e-06 | 3.67e-05 | 37.7 | 0.968 | −5.14e-08 | −7.19e-08 | 0.0863 | yes | 0 | leaves its sector (6.34e+07) | 1.66 | 0.968 (top periodic) | 5.58e-09 | 10.8 | AT THE ANGULAR LIMIT |
| `I_A24_time+_s2` | 1.43e-06 | −1.81e-05 | 0.000162 | 59.4 | 0.676 | −1.48e-06 | −7.84e-07 | 0.433 | yes | 0 | leaves its sector (1.09e+08) | 7.02 | 0.676 (top periodic) | 2.24e-08 | 20 | AT THE ANGULAR LIMIT |
| `I_A24_dir-_s2` | 1.43e-06 | −3.03e-05 | 0.000193 | 111 | 0.288 | −2.3e-06 | −1.59e-06 | 0.524 | yes | 0 | leaves its sector (1.87e+08) | 24.6 | 0.288 (top periodic) | 2.77e-08 | 14.8 | AT THE ANGULAR LIMIT |
| `I_A24_dir+_s2_n0` | 1.43e-06 | −1.8e-06 | −1.8e-06 | 1.15 | 3.39e-17 | −1.86e-09 | −1.86e-09 | 0.0104 | yes | 0 | no n | 1.15 | 3.39e-17 (top periodic) | 8.82e-21 | 7.91e-11 | none |
| `I_A24_dir-_s2_n0` | 1.43e-06 | −1.8e-06 | −1.8e-06 | 1.15 | 3.39e-17 | −1.86e-09 | −1.86e-09 | 0.0104 | yes | 0 | no n | 1.15 | 3.39e-17 (top periodic) | 8.82e-21 | 7.91e-11 | none |
| `I_A24_dir+_s2_n7475` | 1.43e-06 | −8.29e-06 | 3.68e-05 | 37.8 | 0.961 | −5.41e-08 | −7.18e-08 | 0.0866 | yes | 0 | leaves its sector (6.48e+07) | 1.67 | 0.961 (top periodic) | 5.59e-09 | 10.9 | AT THE ANGULAR LIMIT |
| `I_A24_time+_s2_n7475` | 1.43e-06 | −1.3e-05 | 8.27e-05 | 47.6 | 0.845 | −7.76e-08 | −4.55e-07 | 0.35 | yes | 0 | leaves its sector (7.93e+07) | 3.77 | 0.845 (top periodic) | 1.19e-08 | 14.8 | AT THE ANGULAR LIMIT |
| `I_A24_dir+_s1` | 0.000139 | −0.00109 | 0.00455 | 12.5 | 0.582 | −1.41e-06 | −1.88e-05 | 0.173 | yes | 0 | leaves its sector (2.09e+07) | 2.76 | 0.582 (top periodic) | 7e-07 | 10.4 | AT THE ANGULAR LIMIT |
| `I_A24_time+_s1` | 0.000139 | −0.00347 | 0.00935 | 50.4 | 0.0266 | −8.47e-05 | −7.45e-05 | 0.214 | yes | 0 | leaves its sector (9.1e+07) | 40.8 | 0.631 (top anti) | 1.59e-06 | 7.39 | AT THE ANGULAR LIMIT |
| `II_A24_dir+_s2` | 1.43e-06 | −0.00159 | −0.00133 | 83 | 0.691 | −1.57e-05 | −1.26e-05 | 0.0794 | yes | 0 | leaves its sector (1.19e+08) | 43.9 | 0.691 (top periodic) | 3.16e-08 | 0.321 | AT THE ANGULAR LIMIT |
| `II_A24_time+_s2` | 1.43e-06 | −0.0016 | −0.00131 | 82.4 | 0.684 | −1.63e-05 | −1.32e-05 | 0.0825 | yes | 0 | leaves its sector (1.28e+08) | 43.9 | 0.684 (top periodic) | 3.53e-08 | 0.356 | AT THE ANGULAR LIMIT |

The facts these tables hold, stated as facts of the stored states:

| Fact | What The Files Hold |
| --- | --- |
| the two evaluations of the energy at the stop | they agreed at the n = 0 pair (−1.8e-06 by both). They agreed in sign and not in size at the B24 stops (−1.64e-06 by (E1), −1.11e-06 by the lab frame for the pair-to-director kick; −1.85e-06 and −2.64e-07 for the pair-to-time kick) and at path II's (−0.00159 and −0.00133; −0.0016 and −0.00131). They disagreed in sign at the 10 other stops, every A24 and A48 stop with the common perturbation, s = 1e-1 included: below the line by (E1) on N angles, above it by the lab frame, by 3.67e-05 to 0.00935 of $`E_{\mathrm{line}}`$ |
| the energy at the cap | each of the last ten steps of every run lowered the energy, no step of any run raised it, and the last ten steps carried between 0.0104 and 0.524 of the run's whole drop below the line |
| the size of the last steps | the last step's change lay between −1.86e-09 and −8.47e-05 of $`E_{\mathrm{line}}`$; on the record kicks at s = 1e-2, between −3.03e-08 (B24) and −1.48e-06 (A24, pair-to-time) |
| the drop at the stop, (E1) on N angles | on the record kicks, between 1.64e-06 and 1.92e-05 of $`E_{\mathrm{line}}`$ below the line, against 1.43e-06 to 1.44e-06 at the start; path II's stops lay lower, 0.00159 and 0.0016 |
| the size of the search | the change from the line at the stop was 12.5 to 111 times the kick's norm in every run with the common perturbation, 1.15 times at the n = 0 pair; its share at the two top periodic numbers was 0.288 to 0.99 in those runs except `I_A24_time+_s1` (0.0266, where the top antiperiodic numbers held 0.631). On A48 the top periodic numbers are 22 and 23; the common perturbation $`n`$ holds integer numbers up to 11 only. The plan's P9 (§ 4): "P9, on a toy of the grid family with a core and negative values (−267 in the metric), ran 200 damped steps through the read's driver with the two signs images to the bit, the energy falling from $`6.95 \times 10^{-5}`$ to $`2.15 \times 10^{-5}`$ and no switch to exact steps within the cap" |
| the counts | at every stop above the line's own count on the same grid: 453 to 2106 at $`-10^{-5}`$ on A24 and B24 against 88, 1226 to 1936 on A48 against 184; no count was singular |
| the shift parameter and the gradient | λ of the last kept damped step between 0.01 and 1, the largest λ of a kept step 10; the gradient ratio between 0.00116 (the n = 0 pair) and 0.302 |
| the sector and the residual | every run with $`n`$ read "leaves its sector", $`A_{\mathrm{other}}`$ between 2.09e+07 and 1.87e+08; $`A_{\mathrm{ps}}`$ between 1.04 and 43.9 |
| the angular reach | every run with $`n`$ carried the flag AT THE ANGULAR LIMIT on both of its conditions: the largest number fraction between 0.288 and 0.99, at the two top periodic numbers in every run but one (the top antiperiodic numbers in `I_A24_time+_s1`), and the rotation diagnostic between 0.321 and 33.8 times the drop. The n = 0 pair carried no flag (fraction 3.39e-17, rotation diagnostic 8.82e-21) |
| the three resolutions at the stop | pair-to-director +: drops 8.33e-06 (A24), 1.64e-06 (B24), 1.25e-05 (A48) of $`E_{\mathrm{line}}`$ by (E1) on N angles; pair-to-time +: 1.81e-05, 1.85e-06, 1.92e-05 |

**Upper bounds.** The energy at a stop is an upper bound of (E1) on that resolution, with its N angles, on the lowest energy reachable from the start. For the 10 stops whose energy on 2N angles lay above the line (§ 8b), it cannot be read as an upper bound for the field the samples represent.

The energy along every descent, against the step, with the damped caps marked; each curve ends at the stop:

![The energy below the line by (E1) on the run's own number of angles, relative to the line's energy, against the damped step: path I on A24, B24 and A48 at s = 1e-2 (the record kicks, the second sign, the second seed and the n = 0 pair on A24), path I on A24 at s = 1e-1, and path II on A24 after its L-BFGS-B part; the damped cap of each path marked. On B24 the two signs of the pair-to-director kick overlap; the n = 0 pair overlaps on A24. § 8b gives the same stops on more angles.](../plots/m5_74_descent.png)

## 5. The readouts at the stop

Every readout below is "at the stop": no endpoint word rests on it. Per record kick and resolution, O1 to O3 (O1 the drop in the energy's own units, by (E1) on N angles; Σ at the start beside Σ at the stop; the carrier is the eigenvalue with the larger $`\lvert S_c \rvert + P_c`$, with the sign of its average and of its largest deviation):

| Kick | Res. | O1 Drop | O2 $`S_d`$ | $`S_t`$ | $`P_3`$ | $`P_4`$ | Σ | Σ At The Start | Carrier | Its Signs | Gap Change | O3 $`A_{\mathrm{other}}`$ | Sector |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pair-to-director | A24 | 5.165e-10 | −2.76e-08 | 2.78e-08 | 7.37e-07 | 7.38e-07 | 7.38e-07 | 1e-09 | time-like (lambda_(4)) | +1, +1 | 5.54e-08 | 6.34e+07 | leaves its sector |
| pair-to-director | B24 | 1.015e-10 | −7.06e-09 | 7.1e-09 | 1.25e-07 | 1.25e-07 | 1.25e-07 | 1.01e-09 | time-like (lambda_(4)) | +1, +1 | 1.42e-08 | 3.37e+07 | leaves its sector |
| pair-to-director | A48 | 7.724e-10 | −8.75e-09 | 8.95e-09 | 4.27e-07 | 4.33e-07 | 4.33e-07 | 1e-09 | time-like (lambda_(4)) | +1, +1 | 1.77e-08 | 5.46e+07 | leaves its sector |
| pair-to-time | A24 | 1.122e-09 | −2.46e-08 | 2.48e-08 | 7.33e-07 | 7.3e-07 | 7.33e-07 | 3.34e-10 | director-like (lambda_(3)) | −1, −1 | 4.94e-08 | 1.09e+08 | leaves its sector |
| pair-to-time | B24 | 1.149e-10 | −1e-08 | 1.01e-08 | 2.18e-07 | 2.18e-07 | 2.18e-07 | 3.36e-10 | director-like (lambda_(3)) | −1, −1 | 2.01e-08 | 4.32e+07 | leaves its sector |
| pair-to-time | A48 | 1.193e-09 | −2.07e-08 | 2.09e-08 | 4.75e-07 | 4.76e-07 | 4.76e-07 | 3.34e-10 | time-like (lambda_(4)) | +1, +1 | 4.16e-08 | 7.23e+07 | leaves its sector |

O4 to O6 (the residual and its two parts, each against its own start; the largest tilt and the radius of the core's zero; the wall fraction $`W`$, the number fractions, the inner-cut fraction, the rotation diagnostic, and the energy by M5.73's lab-frame density on 96 lab angles beside (E1)'s on N angles):

| Kick | Res. | O4 $`A_{\mathrm{ps}}`$ | Director Part | Time Part | O5 Largest Tilt | Zero Radius | O6 $`W`$ | Family Fractions (Periodic, Anti) | Top-Number Fractions (Periodic, Anti) | Inner-Cut Fraction | Rotation Diagnostic | Lab-Frame Energy (96 Angles) | (E1) Energy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pair-to-director | A24 | 1.66 | 1.65 | 3.56e+05 | 1.44e-09 | 0 | 3.42e-07 | 0.0179, 2.51e-06 | 0.968, 1.72e-05 | 5.07e-18 | 5.58e-09 | 6.2008055e-05 | 6.2005264e-05 |
| pair-to-director | B24 | 1.04 | 1.04 | 3.9e+04 | 5.13e-10 | 0 | 4.17e-19 | 0.00641, 1.11e-08 | 0.99, 7.07e-07 | 1.82e-17 | 6.52e-11 | 6.2003817e-05 | 6.2003785e-05 |
| pair-to-director | A48 | 3.95 | 1.88 | 6.83e+06 | 2.13e-09 | 0 | 2.68e-05 | 0.0318, 9.26e-05 | 0.85, 0.00886 | 6.84e-18 | 1.8e-08 | 6.2014027e-05 | 6.2005008e-05 |
| pair-to-time | A24 | 7.02 | 1.28e+07 | 4.01 | 6.97e-10 | 0 | 0.000194 | 0.0241, 0.000202 | 0.676, 0.00834 | 2.04e-18 | 2.24e-08 | 6.2015849e-05 | 6.2004658e-05 |
| pair-to-time | B24 | 1.05 | 7.12e+04 | 1.05 | 5.59e-11 | 0 | 1.43e-18 | 0.00751, 4.2e-08 | 0.989, 1.26e-06 | 1.32e-17 | 1.97e-10 | 6.200387e-05 | 6.2003771e-05 |
| pair-to-time | A48 | 4.23 | 8.01e+06 | 2.19 | 3.76e-09 | 0 | 2.14e-05 | 0.0534, 0.000233 | 0.423, 0.00254 | 4.62e-18 | 4.03e-08 | 6.2024726e-05 | 6.2004587e-05 |

No stop carried REACHES THE WALL, AT THE INNER CUT or ENERGY ROSE. The readouts of every other run (the second sign, the n = 0 pair, the second seed, s = 1e-1, path II), the radial profiles of O2 and the energy at every step are in the summary. The sections of O7 at the start (A24) and at the stop on each resolution:

![The sections of O7 on the disk of radius 0.5 around the axis, for the pair-to-director + and the pair-to-time + record kicks: the start on A24 and the stop on A24, B24 and A48; columns the director-like eigenvalue minus 1, the time-like eigenvalue minus g, the weak half-gap, and the size of the pair-to-director and pair-to-time entries of the lab field; each panel on its own color scale. In the start panels the largest values were: pair-to-director kick, 1e-09, 7.2e-12, 0.014, 3.1e-05, 1e-11; pair-to-time kick, 1.1e-11, 3.3e-10, 0.014, 8.5e-12, 3.1e-05; the patterns at 1e-11 to 1e-12 are of that size only.](../plots/m5_74_sections.png)

## 6. The controls

Every control ran under the one frozen identity and was met at its first try after the freeze; each failing input failed. The tries were counted from the freeze. While the code was built, before Amendment 1 was written, C-1, C-3, C-4, C-8 and C-9 had been run on inputs that the record later used, with readings the same to the printed digits or of the same order, C-5 had been started and had stopped on an error of its script, and C-2 had been run on another input (§ 15 of the plan); none of them read the stored line. C-9 (d)'s reading off the scan's points, d = 4.3e-10, was known when the bar there was changed from $`10^{-12}`$ to $`10^{-8}`$: under the bar as first written C-9 was not met, and since C-9 guards every word, both endpoint words would have read NOT DECIDED in place of NOT CONVERGED. C-6 (a) and C-7 were read after the pool; C-10's second listing was taken at the start of the final process, which then wrote only under the run folder, and a later rehash of the stored folders, made independently after the run, found the same 12906 files with no difference.

| Control | Tries | Met | Read | Plan Time | Failing Input, As It Read | Guards |
| --- | --- | --- | --- | --- | --- | --- |
| C-1 | 1 | yes | A24: 3.9e-16; A48: 3.9e-16; B24: 1.8e-15; B48: 1.6e-15 | IE-G within 1e-13 relative on the closed form on grids A and B at 24 and 48 angles (run on A at 8 and 16: 3.9e-16) | D_phi without its (1/2) [J, .] term: relative errors 0.2, 0.2, 0.2, 0.2 | L1, every energy |
| C-2 | 1 | yes | 1.6e-10 of the largest entry, 60 entries, smallest gap 0.16 | central differences within 1e-6 of the largest gradient entry (run on a toy of 40 radii: 1e-9 to 1e-7 on entries above 1e-5) | the adjoint of D_phi without its [J, .] part: 0.042 | both paths |
| C-3 | 1 | yes | (a) 8.7e-15, per entry 2.9e-12; (b) at most 5.2e-16, per entry 1.9e-13; (c) half-gap 1e-2 to 1e-10: at most 6.9e-16, per entry 9.1e-13 | within 1e-12 (a), 1e-6 (b), 1e-8 (c) of the largest entry, each entry above 1e-10 of the largest within 1e-6 of itself (no plan-time number; derived) | the weak-strong blocks of the derivative inputs left out: 0.0049, per entry 6: not met | L2, L4, path I |
| C-4 | 1 | yes | (a) 5.8e-09; (b) at most 5.8e-12 | (a) within 1e-6; (b) within 1e-10 relative at nu = 1/2, 3/2, 7/2 and n = 0, 1, 3 (derived) | the antiperiodic rows of D_phi replaced by the periodic matrix: half-integer numbers off by 0.00012 to 0.00075; integer numbers unchanged | L4, L5, path I |
| C-5 | 1 | yes | (i) energies equal, mirror distance 2.1e-17, 37 damped and 5 exact; (ii) 8.4e-05 relative apart; (iii) returns in 13 exact steps; (iv) seven outcomes: the met case no word, the six others NOT CONTINUED, each with its own reason; (v) the segmented path equal to the bit | (i) energies equal within 1e-9, distance at most 1e-4 (P5: to the bit, 2.1e-17); (ii) energies 8.4e-5 relative apart (P5); (iii) returns (P5: 13 exact steps); (iv) every outcome of the driver reads its word | (i) to (iii) are each other's failing inputs; (iv) its own: each reads the other's rule as not met | path I |
| C-6 | 1 | yes | (a) 420 iterates per sign equal to the bit under the director flip; the energies at the stops equal to the bit (6.200566856e-05); (b) not compared: no endpoint | (a) every iterate of the − sign the image by D of the + sign's, equal to the bit, the energies equal to the bit (P9: 200 damped steps on a toy, equal to the bit); (b) a print | a term breaking the director flip added to (E1), 1e-12 of the energy, linear in a13 at one node: the iterates part (3 iterates per sign, one damped step) | (a) every word; (b) nothing |
| C-7 | 1 | yes | C7_A24_s2: RETURNS TO THE LINE; C7_A24_s0: RETURNS TO THE LINE | RETURNS TO THE LINE and DOES NOT FALL at s = 1e-2 and s = 1, the endpoint within 1e-3 of the kick's size from the stored line | the same start with the end test over all ten entries (the run C7F_A24_s2): C7F_A24_s2: NOT CONVERGED, reads NO RETURN | DOES NOT FALL, RETURNS |
| C-8 | 1 | yes | 234 at −1e-06: 716 (716); 234 at −1e-05: 716 (716); 234 at −0.0001: 716 (716); 474: 1433 (1433) at the three shifts; L5 met on A24 and B24 | the count equals the known number at three shifts (dense rings, 24 and 48 angles); L5 on A24 and B24 | the count without the Schur update: the counts differ from the known | the end test's counts, L5 |
| C-9 | 1 | yes | (a) Σ = 0, A_ps = 0; (b) S_d 0.0271335252 against 0.0271335252; (c) 0.01, 0.01, 0.01; (d) on the scan α 0.375, d 0; off it α 0.37000000202, d 4.3e-10; (e) DIFFERENT | (a) Sigma = 0, A_ps = 0; (b) within 1e-10 relative; (c) each fraction within 1e-10; (d) alpha within 1e-8 of a step, d below 1e-12 on a scan point, at most 1e-8 off it (amendment 1); (e) DIFFERENT | the time and director columns swapped in the split's reader; the shift's sign reversed: (b) S_d reads 0; (d) α read −0.375 | the readouts, every word |
| C-10 | 1 | yes | 12906 files, the two listings identical, 0 differences | the two listings identical; caches in the run folder, no bytecode written | one byte changed in a copied toy folder: the listings differ | every word |

C-7 in detail (the phases that ran, the distance from the stored line over the kick's size, the energy against the line's). The bump of C-7 was $`\exp ( - (\ln \rho - \ln 0.0615)^2 / 2 )`$ on the trace $`s`$, independent of the angle, normalized to $`\lVert \cdot \rVert_{\mathsf G} = 1`$, its amplitude by the rule of (E3):

| Run | s | End Test Over | Phases | Distance / a | E_end − E_line | C-7 Word | Driver |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `C7_A24_s2` | 1e-2 | the line's own sector | 0 damped, 2 exact | 1.4e-11 | 0 | RETURNS TO THE LINE | endpoint |
| `C7_A24_s0` | 1 | the line's own sector | 0 damped, 3 exact | 3e-15 | 0 | RETURNS TO THE LINE | endpoint |
| `C7F_A24_s2` | 1e-2 | all ten entries | 200 damped, 0 exact | 0.077 | 2.22e-11 | NO RETURN | NOT CONVERGED |

C-6 (b) printed nothing (no endpoint, § 8). C-6 (a) was read on the stops, the runs having no endpoints (§ 3; § 11, row 9); the summary's consistency checks read its 420 iterate hashes per sign again from the two result files and found them equal under the director flip.

## 7. The carries and the pre-test

On each resolution, before any kick, every check of § 2 met; every stored profile's sha256 matched its end file.

| Res. | L1 (E1) At The Line (Relative To IE-G; Stored E_continued) | L2 Half Decrement / E | L3 Met (Dir, Time) | L4 Relative (Dir, Time) | L5 Count (Due) | Stored Values (Dir, Time) | Other Pair's Weight |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A24 | 6.200578001e-05 (2.2e-16; stored 6.200578001e-05) | 7.4e-29 | yes, yes | 2.5e-10, 4e-11 | 88 (88) | −5.680795867, −5.681091571 | 3.2e-11, 4.7e-13 |
| B24 | 6.200388608e-05 (8.7e-16; stored 6.200388608e-05) | 2.9e-28 | yes, yes | 9.1e-11, 2.3e-10 | 88 (88) | −5.68072644, −5.681022157 | 7.8e-12, 7.4e-12 |
| A48 | 6.200578001e-05 (2.2e-16; stored 6.200578001e-05) | 2.7e-28 | yes, yes | 2.5e-10, 4e-11 | 184 (printed) | −5.680795867, −5.681091571 | 3.2e-11, 4.7e-13 |

The bars: L1 $`10^{-13}`$, L2 $`10^{-24}`$, L3 $`10^{-6}`$, L4 $`10^{-8}`$; L5 88 on A24 and B24, printed on A48. The pre-test (E4), on (E1) and by M5.73's `lab_change`, at s = 1e-2, 1e-2.5, 1e-3:

| Res. | Vector | a(1e-2) | R At s = 1e-2, 1e-2.5, 1e-3 (E1) | Word | R By lab_change | Word | ΔE(a) − ΔE(−a) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A24 | pair-to-director | 5.59e-06 | 0.99972303, 0.99997231, 0.99999728 | MET | 0.99972303, 0.9999723, 0.99999723 | MET | 0, 0, 0 |
| A24 | pair-to-time | 5.594e-06 | 0.99972267, 0.99997227, 0.99999723 | MET | 0.99972267, 0.99997227, 0.99999723 | MET | 0, 0, 0 |
| B24 | pair-to-director | 5.606e-06 | 0.99972146, 0.99997215, 0.99999725 | MET | 0.99972146, 0.99997215, 0.99999721 | MET | 0, 0, 0 |
| B24 | pair-to-time | 5.61e-06 | 0.9997211, 0.99997211, 0.99999721 | MET | 0.9997211, 0.99997211, 0.99999721 | MET | 0, 0, 0 |
| A48 | pair-to-director | 5.59e-06 | 0.99972303, 0.99997231, 0.99999727 | MET | 0.99972303, 0.9999723, 0.99999723 | MET | 0, 0, 0 |
| A48 | pair-to-time | 5.594e-06 | 0.99972267, 0.99997227, 0.99999723 | MET | 0.99972267, 0.99997227, 0.99999723 | MET | 0, 0, 0 |

Every start's energy lay below the line's (§ 4, "Start Below The Line"), so every start was relaxed; none read NOT A DESCENT START.

## 8. The second route, the second seed, the larger amplitude, the two signs

These are prints, with no word. The plan compares endpoints by the energy within $`10^{-9} E_{\mathrm{line}}`$ and (E7); with no endpoint the words file read every one of them "no endpoint" (the second seed, path II and s = 1e-1, for each kick) or "not compared (a run without an endpoint or not run)" (C-6 (b) on each resolution), and (E7) was not evaluated on any stop. The energies at the stops by (E1) on N angles, from the same start or the same pair of starts:

| Group | Run | Energy At The Stop | Drop / $`E_{\mathrm{line}}`$ |
| --- | --- | --- | --- |
| pair-to-director, A24 | `I_A24_dir+_s2` | 6.200526352e-05 | 8.33e-06 |
| pair-to-director, A24 | `I_A24_dir+_s2_n7475` | 6.200526583e-05 | 8.29e-06 |
| pair-to-director, A24 | `II_A24_dir+_s2` | 6.190735599e-05 | 0.00159 |
| pair-to-director, A24 | `I_A24_dir+_s1` | 6.193826509e-05 | 0.00109 |
| pair-to-time, A24 | `I_A24_time+_s2` | 6.200465845e-05 | 1.81e-05 |
| pair-to-time, A24 | `I_A24_time+_s2_n7475` | 6.20049759e-05 | 1.3e-05 |
| pair-to-time, A24 | `II_A24_time+_s2` | 6.190677522e-05 | 0.0016 |
| pair-to-time, A24 | `I_A24_time+_s1` | 6.179045963e-05 | 0.00347 |
| the two signs, A24 | `I_A24_dir+_s2` | 6.200526352e-05 | 8.33e-06 |
| the two signs, A24 | `I_A24_dir-_s2` | 6.200390028e-05 | 3.03e-05 |
| the two signs, B24 | `I_B24_dir+_s2` | 6.200378456e-05 | 1.64e-06 |
| the two signs, B24 | `I_B24_dir-_s2` | 6.200378456e-05 | 1.64e-06 |
| the two signs, A48 | `I_A48_dir+_s2` | 6.200500756e-05 | 1.25e-05 |
| the two signs, A48 | `I_A48_dir-_s2` | 6.200468592e-05 | 1.76e-05 |
| the two signs, A24, n = 0 | `I_A24_dir+_s2_n0` | 6.200566856e-05 | 1.8e-06 |
| the two signs, A24, n = 0 | `I_A24_dir-_s2_n0` | 6.200566856e-05 | 1.8e-06 |

The two signs of the pair-to-director kick at the stops, to twelve digits:

| Res. | Energy At The Stop, + | Energy At The Stop, − | Difference / $`E_{\mathrm{line}}`$ |
| --- | --- | --- | --- |
| A24 | 6.20052635162e-05 | 6.20039002833e-05 | 2.2e-05 |
| B24 | 6.20037845558e-05 | 6.20037845611e-05 | 8.6e-11 |
| A48 | 6.20050075619e-05 | 6.200468592e-05 | 5.2e-06 |

The B24 stops of the two signs agreed to nine digits (a difference of 8.6e-11 of $`E_{\mathrm{line}}`$). Path II started from the same state as path I's record run of its kick; its stop lay lower than path I's stop by about 0.0016 of $`E_{\mathrm{line}}`$ by (E1) on 24 angles, after an L-BFGS-B part of 65 and 64 evaluations that lowered the energy to 0.99866 of the start's (the pair-to-director kick) and 30 damped steps. The s = 1e-1 runs started from another state (§ 4: 0.000139 of $`E_{\mathrm{line}}`$ below the line).

## 8b. A read made after the words: the same stops on more angles

This read carries no word and changes none. It was made after the words by [`m5_74_angles.py`](../scripts/m5_74_angles.py), outside the frozen set, and it is the one place where an energy was evaluated on a stored state outside the record. For each of the 17 kicked runs it took the stored start and stop, interpolated them exactly in angle (the grid's co-rotating numbers kept as they were, none added), and evaluated (E1) itself on the run's own radial grid with N, 2N and 4N angles, as a change from the line summed per sample:

```math
\Delta_n (X) = E_{\mathrm{PG}}^{(n)} \left[ I_n X \right] - E_{\mathrm{PG}}^{(n)} \left[ X_{\mathrm{line}}^{(n)} \right] , \qquad n \in \lbrace N, 2N, 4N \rbrace
```

with $`I_n`$ the exact spectral interpolation to n angles; held fixed were the radial grid, the functional, the wall ring and the axis node's lab matrix. Beside it, the line's own energy by M5.73's lab-frame density on 96 lab angles. The results are in the summary under `after_the_words`.

| Run | N | Start: (E1) Change On N, 2N, 4N / $`E_{\mathrm{line}}`$ | Stop: (E1) Change On N, 2N, 4N / $`E_{\mathrm{line}}`$ | Stop: Lab-Frame Change / $`E_{\mathrm{line}}`$ | Line: Lab-Frame Change / $`E_{\mathrm{line}}`$ | Stop On 2N Against The Line |
| --- | --- | --- | --- | --- | --- | --- |
| `I_A48_dir+_s2` | 48 | −1.43e-06, −1.43e-06, −1.43e-06 | −1.246e-05, 0.000133, 0.000133 | 0.000133 | 2.2e-16 | above |
| `I_A48_time+_s2` | 48 | −1.43e-06, −1.43e-06, −1.43e-06 | −1.925e-05, 0.0003056, 0.0003056 | 0.0003056 | 2.2e-16 | above |
| `I_A48_dir-_s2` | 48 | −1.43e-06, −1.43e-06, −1.43e-06 | −1.764e-05, 0.0002726, 0.0002726 | 0.0002726 | 2.2e-16 | above |
| `I_B24_dir+_s2` | 24 | −1.44e-06, −1.44e-06, −1.44e-06 | −1.637e-06, −1.112e-06, −1.112e-06 | −1.112e-06 | 4.4e-16 | below |
| `I_B24_time+_s2` | 24 | −1.44e-06, −1.44e-06, −1.44e-06 | −1.853e-06, −2.644e-07, −2.644e-07 | −2.644e-07 | 4.4e-16 | below |
| `I_B24_dir-_s2` | 24 | −1.44e-06, −1.44e-06, −1.44e-06 | −1.637e-06, −1.111e-06, −1.111e-06 | −1.111e-06 | 4.4e-16 | below |
| `I_A24_dir+_s2` | 24 | −1.43e-06, −1.43e-06, −1.43e-06 | −8.33e-06, 3.669e-05, 3.669e-05 | 3.669e-05 | 2.2e-16 | above |
| `I_A24_time+_s2` | 24 | −1.43e-06, −1.43e-06, −1.43e-06 | −1.809e-05, 0.0001624, 0.0001624 | 0.0001624 | 2.2e-16 | above |
| `I_A24_dir-_s2` | 24 | −1.43e-06, −1.43e-06, −1.43e-06 | −3.032e-05, 0.0001934, 0.0001934 | 0.0001934 | 2.2e-16 | above |
| `I_A24_dir+_s2_n0` | 24 | −1.43e-06, −1.43e-06, −1.43e-06 | −1.797e-06, −1.797e-06, −1.797e-06 | −1.797e-06 | 2.2e-16 | below |
| `I_A24_dir-_s2_n0` | 24 | −1.43e-06, −1.43e-06, −1.43e-06 | −1.797e-06, −1.797e-06, −1.797e-06 | −1.797e-06 | 2.2e-16 | below |
| `I_A24_dir+_s2_n7475` | 24 | −1.43e-06, −1.43e-06, −1.43e-06 | −8.292e-06, 3.676e-05, 3.676e-05 | 3.676e-05 | 2.2e-16 | above |
| `I_A24_time+_s2_n7475` | 24 | −1.43e-06, −1.43e-06, −1.43e-06 | −1.297e-05, 8.269e-05, 8.269e-05 | 8.269e-05 | 2.2e-16 | above |
| `I_A24_dir+_s1` | 24 | −0.000139, −0.000139, −0.000139 | −0.001089, 0.004553, 0.004553 | 0.004553 | 2.2e-16 | above |
| `I_A24_time+_s1` | 24 | −0.000139, −0.000139, −0.000139 | −0.003473, 0.009352, 0.009352 | 0.009352 | 2.2e-16 | above |
| `II_A24_dir+_s2` | 24 | −1.43e-06, −1.43e-06, −1.43e-06 | −0.001587, −0.001333, −0.001333 | −0.001333 | 2.2e-16 | below |
| `II_A24_time+_s2` | 24 | −1.43e-06, −1.43e-06, −1.43e-06 | −0.001597, −0.001312, −0.001312 | −0.001312 | 2.2e-16 | below |

The facts. Every start read the same on N, 2N and 4N angles. At the n = 0 pair the stop read the same on all three, −1.797e-06. At the other 15 stops the values on 2N and 4N angles agreed with each other and with the lab-frame energy, which uses the same interpolation, and not with the value on N angles. At the 13 of path I, every path-I run with the common perturbation, the energy on 2N angles had risen from the start, so the fall along those descents is a property of the grid's angular sampling and not of the field the samples represent. At the two stops of path II it had fallen: 0.84 and 0.82 of the drop on 24 angles was there on 48 and 96. An independent evaluation, with an interpolation of its own and on 2N and 3N angles, gave the same values at six of the stops and their starts. The line's own lab-frame energy lay within 4.4e-16 of its (E1) energy.

| Stops | Energy On 2N Angles, Against The Line | Against The Run's Own Start |
| --- | --- | --- |
| A24, path I with the perturbation (seven) | above, by 3.669e-05 to 0.009352 of $`E_{\mathrm{line}}`$ | risen |
| A48 (three) | above, by 0.000133 to 0.0003056 | risen |
| B24 (three) | below, by 2.644e-07 to 1.112e-06 | risen: the starts lay 1.44e-06 below |
| the n = 0 pair, A24 | below, by 1.797e-06 | fallen: the start lay 1.43e-06 below |
| path II, A24 (two) | below, by 0.001312 and 0.001333 | fallen: the starts lay 1.43e-06 below |

No run reached an endpoint on any number of angles, and no word rests on this table.

## 9. The author's registered expectation and the dated opinion

The registered expectation (2026-12-14): "the 3/2 kick lowers the energy, and the endpoint splits the spectator pair, with the two signs of the kick (or the two spectator choices) reaching mirror-equivalent endpoints of equal energy." The dated opinion (2026-12-15): "we now expect DIFFERENT, with the director-like choice (vacuum 1, nearer the pair) falling further." By the plan's tables (§ 6 and its section on the author's answers):

| Outcome | Against The Registered Expectation (2026-12-14) | Against The Dated Opinion (2026-12-15) |
| --- | --- | --- |
| energy NOT DECIDED (both kicks); endpoint NOT CONVERGED (both kicks); the two spectator choices NOT DECIDED | no statement either way | no statement either way |

The words file gave the same: "no statement either way" against both. Under each other reading of § 3 the outcome reads the same. The drops at the stops (§ 4) are upper-bound energies of states with no endpoint word, and the plan reads neither statement against them; nor does the read of § 8b, which carries no word.

## 10. The amendment and the reads

**§ 14 in the plan's words.** "1. The flag ENERGY ROSE is given when an exact step raises the energy by more than $`10^{-12} \ \lvert E_{\mathrm{line}} \rvert`$ of the run's resolution, or when the endpoint lies above its start by more than that. A smaller rise is recorded with its step and its size and is printed, with the measured round-off of the energy's evaluation beside it, and gives no flag. 2. C-9 (d) reads: at a shift on a point of (E7)'s scan, α within $`10^{-8}`$ of a step and d below $`10^{-12}`$; at a shift off the scan's points, α within $`10^{-8}`$ of a step and d at most $`10^{-8}`$. Its failing input is unchanged. No rule of this plan reads d below $`10^{-4}`$. 3. In (E7) the minimum over α is taken over two turns: $`2 N_\varphi`$ steps with 16 subdivisions of each, then the golden-section refinement as written. The minimum over the first turn alone is printed beside it." § 14 adds: "The amendment was made on the user's word, before the scripts were frozen: nothing had run on the stored line, no control had run at its own input, and no kicked state existed."

**§ 15 in the plan's words**, the correction: "§ 14 states that 'no control had run at its own input' when the amendment was made. That was wrong. While the code was being built, and before the amendment was written, C-1, C-3, C-4, C-8 and C-9 had been run on inputs that the record later used, with readings the same to the printed digits or of the same order; C-5 had been started and had stopped on an error of its script; C-2 had been run on another input. None of them reads the stored line, so the other two statements of § 14 hold: nothing had run on the stored line, and no kicked state existed." And: "under the bar as first written C-9 was not met, and since C-9 guards every word, both endpoint words would have read NOT DECIDED ('a guarding control not met') in place of NOT CONVERGED. No word that makes a statement on the line depends on it, since the run gave none."

| Rule | As Amended | As First Written |
| --- | --- | --- |
| 1, ENERGY ROSE | no exact step ran and no stop lay above its start: 0 rises recorded in every run, no flag (bound 6.2e-17 in the energy's units) | no rise, no flag |
| 2, C-9 (d) | on the scan point: α 0.375, d 0; off it: α 0.37000000202 (2.0e-9 of a step from the known 0.37), d 4.3e-10, within $`10^{-8}`$: met. The bar was set after this reading had been seen (§ 15) | on the scan point met; off it d 4.3e-10 is not below $`10^{-12}`$: part (d) not met (the record's `met_as_first_written`: false); C-9 not met, and both endpoint words NOT DECIDED |
| 3, (E7) over two turns | (E7) entered only C-9 (d), no endpoint being compared: d 0 and 4.3e-10 | the minimum over the first turn alone, printed beside: the same, 0 and 4.3e-10 |

**An independent check of the code before the freeze.** Before anything ran on the stored line, the code was checked independently on a bit-identical copy, with tests of its own: 2 blockers, 6 major and 9 minor findings. A second check of the revision read 13 of the 17 closed, three in part and one open, and found 1 blocker, 2 major and 4 minor new points, which were folded before the freeze; the open minor point (a file that a desktop file browser may rewrite in a stored folder could fail C-10 on correct output) stayed open, and C-10 read its two listings identical. What the check changed in the code: the agreement across resolutions came to include the drop by the rule of FALLS and every flag, ENERGY ROSE among them; a read became everything one frozen identity produces, every record stamped with it, a code fault followed by a new read from the start and the two reads compared, the earlier one the record where any number differs; one try counter outside the reads, a try spent by a miss; C-10's first listing written once per go and every later listing compared with it; a resolution with a missed carry check starts no run; a value that is not finite before the driver sees it is a code fault; the radial profiles saved; the state and its counters written as one file; the memory rule taken from the launch; a cut during the prints at an endpoint keeps the endpoint; C-5 exercising the segmented path; C-7's failing input run as the plan words it; the cut order decided once per go; path II checking its gradient and the identity of its saved state. None of the fault, new-read or cut paths was exercised in the run: one read, no fault, nothing cut.

## 11. Deviations and readings

| # | The Plan's Sentence | The Reading Taken | Direction | A Word Rests On It |
| --- | --- | --- | --- | --- |
| 1 | Research body: "The script `m5_74_kick.py`" | the code was split by part into `m5_74_kick.py` and `m5_74_run.py` (one file would pass 3000 lines); a deviation of form | neither | none |
| 2 | (E2): "the displacement changes only the entries $`M_{13} = M_{31}`$, $`M_{23} = M_{32}`$" | the kick held the recomputed vector's entries of its own pair only; the other pair's weight was printed in the carry (§ 7: at most 3.2e-11); without it the starts are not exactly in their sectors | neither | C-6 (a), at the bit level |
| 3 | § 8: "A run holds at most two banded arrays of its resolution" | the read's driver, unchanged, held up to four at once (a new array from the factorization, a copy at each damped try); four were declared per run under the memory rule | stricter (for memory) | none |
| 4 | § 8, checkpoints: "every run saves its state ... every 10 steps and at any stop; a resume continues from it with the same arithmetic" | path I called the unchanged driver in segments of at most 10 steps with λ carried, equal to the bit to one call (C-5 (v)), one extra Hessian per segment; path II saved its L-BFGS-B iterate every 10 iterations and a resume would run that part again from its start. No run was resumed | neither | none |
| 5 | C-3 (b): "against central differences of the gradient of the density" | the differences taken in 40 digits (float differences cannot meet the per-entry bar on entries near $`10^{-10}`$ of the largest) | stricter | C-3, which guards L2, L4 and path I |
| 6 | C-5 (ii): "energies $`8.4 \times 10^{-5}`$ relative apart" | read as a reproduction of P5 to the two digits printed, with (i)'s rule failing on it | neither | C-5, which guards path I |
| 7 | C-7, the failing input: "the same start with the end test over all ten entries: the line must not pass it" | run as its own run of the pool, `C7F_A24_s2` (an extra run beyond § 8's 19) | neither | C-7 (DOES NOT FALL, RETURNS; given by no record kick) |
| 8 | C-8: "the line on A24 and B24 (L5)" | C-8 met only with L5 met on both | stricter | C-8, which guards the counts and L5 |
| 9 | C-6 (a): "both signs run to their ends ... the endpoints' energies equal to the bit" | the runs had no ends; C-6 (a) was read on every iterate up to the stops and on the energies at the stops; bit-level hashes read a signed zero as zero. Read strictly, C-6 (a) was not met | laxer | every word: read strictly, every word would read NOT DECIDED |
| 10 | § 6, where the plan names no bar: the outcome table, the sign of the carrying eigenvalue's deviation, the flags compared | an outcome row was given only when no part read NOT CONVERGED, NOT RESOLVED IN THE GRID or NOT DECIDED; the sign is the pair (sign of the average, sign of the largest deviation); every flag was compared, REACHES THE WALL included; the rotation diagnostic flags any nonzero value where the drop is not positive (no case in this run) | stricter | the endpoint words and the outcome rows (not reached) |
| 11 | § 6: path II and the second seed without an endpoint | the endpoint word would read NOT DECIDED ("the second route did not reach an endpoint"), the word on the two choices NOT DECIDED; not reached, the endpoint words reading NOT CONVERGED first | stricter | the endpoint words and the two choices (not reached) |
| 12 | O6: "the energy by M5.73's lab-frame density on 96 lab angles" | `lab_change` takes a sector field and one harmonic, so M5.73's `density` and `dphi_spectral` were applied to spectrally interpolated lab samples | neither | none (a print) |
| 13 | § 8, the timing unit | it also measured an energy alone, one solve, one count over ring blocks and one 40-digit local Hessian; its hours stay with the local run folder. The cut order cut nothing | neither | none |
| 14 | § 7, three tries; § 8, a code fault | decisions of the run: a read is everything one frozen identity produces; a try is spent by a miss; a serial control not met with tries left stops before the pool; a code fault in the pool starts no new run. None was exercised | stricter | every word (not exercised) |
| 15 | § 4: L-BFGS-B "as the energy rows used it" | scipy's own stopping test with ftol and gtol at 0, the objective over the start's $`\lvert E \rvert`$; it stopped when an iteration lowered the objective by nothing, after 23 and 25 iterations (§ 4) | neither | none (path II gave no endpoint) |
| 16 | the research body: "`m5_74_report.py` (the summary and the figures)" | written after the words, outside the frozen set (its sha256 in § 1 and in the summary); it decides no word and evaluates no field: the sections of the figure are the ones the final process stored, and the drops, step changes, sizes and flag parts of §§ 4 and 5 are arithmetic on stored numbers | neither | none |
| 17 | incidents before the freeze | two bytecode files of the new scripts were written beside them while the code was built and removed before the freeze; from the freeze on every script ran with bytecode writing off, and C-10 read no bytecode written | neither | none |
| 18 | § 6, NOT RESOLVED IN THE GRID: "endpoints on every resolution and the description not agreeing across them, or the flag AT THE ANGULAR LIMIT or AT THE INNER CUT on one" | the code read the flags only where every resolution had an endpoint, so NOT CONVERGED came first; every stop with the common perturbation carried AT THE ANGULAR LIMIT on all three resolutions; under the other reading both endpoint words read NOT RESOLVED IN THE GRID | neither (both withhold every endpoint statement) | both endpoint words |
| 19 | C-9 (d), § 14 item 2, and § 15 | the bar off the scan's points was changed from $`10^{-12}`$ to $`10^{-8}`$ after the reading d = 4.3e-10 had been seen while the code was built; under the bar as first written C-9 was not met | laxer | every word: as first written, both endpoint words NOT DECIDED |
| 20 | C-7: "the line displaced along a smooth bump of the trace $`s`$" | the bump $`\exp ( - (\ln \rho - \ln 0.0615)^2 / 2 )`$ on the trace, normalized in $`\mathsf G`$, its amplitude by the rule of (E3) | neither | C-7 (given by no record kick) |
| 21 | C-10: "before the first control and after the last process" | the second listing was taken at the start of the final process, which then wrote only under the run folder; an independent rehash after the run found the same 12906 files with no difference | laxer | every word |
| 22 | the plan's readouts: none on more angles | the read of § 8b was made after the words, outside the frozen set, and evaluated (E1) on stored states | neither | none |

The reader's own checks of the record (the summary's `consistency`, 12 checks) all held: every record under `items/` carries the one frozen identity, which is the sha256 over the sorted per-file sha256 lines; the tracked scripts equal their frozen copies; every run and control in the words file equals its own result file (the words file leaves out the iterate hashes of the n = 0 runs, which stay in their result files); the driver log's word of every run equals its result; the stored energy trails, counts and saved counters agree with the results; every control has one try after the freeze, met; C-10's two listings hold the same 12906 files and digest; and each endpoint word follows from its runs' ends. Nothing in the result files contradicts the words file or the log; the readings of rows 9, 18 and 19 are where the plan's text and the record part.

## 12. Limits, not computed, the datasets

The plan's § 13, as written:

| Item | Why |
| --- | --- |
| the separable ansatz, the quadratic term on the minor block, the kinetic operator of record | § 9: one short task of its own, a roadmap row to open after this task |
| an endpoint's stability against bending and helical perturbations; its Hessian beyond the counts at three shifts | the cross-section only (§ 1) |
| the − sign of the pair-to-time kick | the image of its + sign under the time flip and the turn by $`2\pi/3`$ |
| a displaced core whose angular error lies below the flag (rotation diagnostic under $`10^{-2}`$ of the drop) | not flagged; it is seen in the spread across resolutions ($`e_E`$) and in the rotation diagnostic, printed at every endpoint (§ 4) |
| the inner cut varied (grids B′, C′); grid C | the budget (§ 8); a change gathering at the inner cut reads NOT RESOLVED IN THE GRID |
| other keys, ε = δ/30, other walls | the object of the author's ask; the budget |
| the time evolution, any kinetic term | a descent of the static functional (§ 4) |
| a value of the continuum functional; the global minimum | the words license a local minimum of (E1) within the band |
| the release candidate the author cites | not downloaded, not read |

Not computed besides, because no run reached an endpoint: the comparisons by (E7) of the prints (§ 8), the spread $`e_E`$ and the agreement across resolutions, and every endpoint reading of § 5. Not printed: the raises within each damped step (not stored), and C-6 (b) and the other prints of § 8 (no endpoint).

**Scope**: 17 damped-Newton and L-BFGS-B descents of the discrete functional (E1) at key H-2 of M5.70 and the wall 8, from the stored ½ line kicked along its pair-to-director and pair-to-time vectors at ν = 3/2 on the resolutions A24, B24 and A48, every one stopped at its damped cap; it licenses NOT CONVERGED and NOT DECIDED as the plan's § 6 gives them, under the three readings of § 3, and the energies at the stops as upper bounds of (E1) on each resolution, which at 10 stops cannot be read as upper bounds for the field (on more angles those stops lay above the line); it does not license any statement on an endpoint, a spectator split, which axis is picked, the equality of the two spectator choices, a value of the continuum functional, or a dynamics.

**The datasets.** The run's files are local, under `research/checkpoints/m5_74/run/`: `items/` holds one JSON per control, carry and run, the words file, and per run the start and the state at the stop (`end.npz`), the saved driver state, the sections and the radial profiles; `carry/` holds the recomputed vectors; `after_words/angles.json` holds the read of § 8b. The summary's `datasets_sha256` lists every local array with its sha256. The run is regenerated from `research/scripts/` by `python3 -I -B m5_74_run.py --freeze --run DIR --mem-rule VALUES`, then `python3 -I -B m5_74_run.py --driver --run DIR` (the serial part, the pool of 20 runs and the final process, in that order; `m5_74_kick.py` passes the same modes on). The read of § 8b is regenerated by `python3 -I -B m5_74_angles.py --out ../checkpoints/m5_74/run/after_words/angles.json`, and the summary, the figures and this page's tables by `python3 -I -B m5_74_report.py --summary ../data/m5_74_summary.json --figures ../plots --tables OUT.md`.
