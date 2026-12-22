# M13.1 method note: the static B = 1 hedgehog of the Adkins-Nappi sector, recomputed in clean rooms

> Task: [M13.1](../tasks/m13_1_task_details.md), the M13 column's certification gate. Record of the run: the [commitment](m13_1_commitment.md) (merged before any value of the author was transcribed) and this note (after the comparison).
>
> **Verdict.** All seven of the author's values are reproduced within the declared tolerances: the energies and inertias within a relative $3.1 \times 10^{-8}$ (tolerance $10^{-6}$), the shear stiffness within $7.0 \times 10^{-8}$ (tolerance $10^{-4}$). These are the numbers of the solver room, the room of record; the other two rooms agree with the author equally well, within $7.7 \times 10^{-8}$ on the stiffness.
>
> **Scope**: one static, spherically symmetric soliton at two parameter sets, solved as radial equations in IEEE double precision; it licenses "the written equations, implemented by parties who were given neither the author's code nor the values, return the author's values at these two sets" and does not license the physics of the sector, its parameter values, the reduction of the rotating problem to the two inertia integrals, the quantized rotor, any other sector, or any `MODELS.md` cell.

## 1. The equations

**The functional** (the author's specification, [task document](../tasks/m13_1_task_details.md#the-system-the-authors-specification-restated)). Units $f_\pi = \hbar = c_{\mathrm{light}} = 1$. A chiral field $U(\mathbf{x}) \in SU(2)$ and the time component $\omega_0$ of a massive vector:

$$
E = \int d^3x \left[ \frac{f_\pi^2}{4} \mathrm{Tr}\left(\partial_i U^\dagger \partial_i U\right) + \frac{f_\pi^2 m_\pi^2}{2} \mathrm{Tr}(1 - U) - \frac{1}{2} (\nabla\omega_0)^2 - \frac{1}{2} m_V^2 \omega_0^2 + g_\omega \omega_0 B^0 \right]
$$

Its five terms are called $E_2$, $E_{m_\pi}$, $E_{\nabla\omega}$, $E_{m_V}$ and $E_{\mathrm{int}}$, each without its sign, so that $E = E_2 + E_{m_\pi} - E_{\nabla\omega} - E_{m_V} + E_{\mathrm{int}}$. The packet called them `T1` to `T5`.

**The ansatz and its density.** $U = \exp\left(i F(r) \hat{\mathbf{r}} \cdot \boldsymbol{\tau}\right)$ with $F(0) = \pi$, $F(\infty) = 0$, $\omega_0 = \omega_0(r)$ regular at the origin and zero at infinity:

$$
B^0(r) = -\frac{F' \sin^2 F}{2\pi^2 r^2}, \qquad N = \int B^0 \ d^3x
$$

**The radial equations**, with $c = g_\omega / (2\pi^2)$:

$$
F'' + \frac{2}{r} F' - \frac{\sin 2F}{r^2} - m_\pi^2 \sin F - c \ \frac{\omega_0' \sin^2 F}{r^2} = 0
$$

$$
\omega_0'' + \frac{2}{r} \omega_0' - m_V^2 \omega_0 - c \ \frac{F' \sin^2 F}{r^2} = 0
$$

**The moment of inertia at zero rotation**, with $\psi(0) = 0$ and $\psi \to 0$ at infinity:

$$
\Lambda_\pi = \frac{8\pi}{3} \int_0^\infty r^2 \sin^2 F \ dr, \qquad -\psi'' + \left(\frac{2}{r^2} + m_V^2\right) \psi = -c \ F' \sin^2 F
$$

$$
\Lambda_{\mathrm{toroidal}} = \frac{8\pi}{3} \int_0^\infty \left[ \psi'^2 + \left( \frac{2}{r^2} + m_V^2 \right) \psi^2 \right] dr
$$

**The shear stiffness.** The solution is carried by $(x, y, z) \to (e^t x, e^{-t} y, z)$, with $F$ carried and $\omega_0$ solved again from its constraint. With $\hat{B}(k)$ the Fourier transform of $B^0$:

$$
E(t) = \frac{E_2}{3} \left( 1 + e^{2t} + e^{-2t} \right) + E_{m_\pi} + \frac{g_\omega^2}{2} \int \frac{d^3k}{(2\pi)^3} \frac{\lvert \hat{B}(k) \rvert^2}{e^{-2t} k_x^2 + e^{2t} k_y^2 + k_z^2 + m_V^2}, \qquad K = E''(0)
$$

The solver room differences this $E(t)$. The audit room takes the derivative first, which leaves one radial equation:

$$
K = \frac{8}{3} \left( E_2 - E_{\nabla\omega} \right) + \frac{64\pi}{15} \int_0^\infty r^2 q h \ dr, \qquad q = \omega_0'' - \frac{\omega_0'}{r}, \qquad -h'' - \frac{2}{r} h' + \left( \frac{6}{r^2} + m_V^2 \right) h = q
$$

**The two sets**, $(f_\pi, m_\pi, m_V, g_\omega)$: A is $(1, 1, \sqrt{3}, 15)$ and B is $(1, 0, \sqrt{3}, 15)$. In set B, $F$ falls as $A/r^2$, so a box of radius $R$ misses $4\pi A^2/R^3$ of $E_2$ at leading order; every value here has that part added.

**The identities used as checks (G3).** Scaling a solution, multiplying the $\omega_0$ equation by $\omega_0$, and multiplying the $\psi$ equation by $\psi$ give

$$
E_2 + 3 E_{m_\pi} = E_{\nabla\omega} + 3 E_{m_V}, \qquad E_{\mathrm{int}} = 2 \left( E_{\nabla\omega} + E_{m_V} \right), \qquad \Lambda_{\mathrm{toroidal}} = -\frac{8\pi}{3} c \int_0^\infty \psi F' \sin^2 F \ dr
$$

**The comparison (G6)**, for each output $Q$ with its declared tolerance $\epsilon$:

$$
\mathrm{agree} \iff \lvert Q_{\mathrm{solver}} - Q_{\mathrm{author}} \rvert \le \epsilon \ \lvert Q_{\mathrm{author}} \rvert
$$

## 2. Equation-to-code map

The rooms implemented the equations independently, by different routes. Links into the returns are pinned to the commitment's merge commit `08c53d1f`.

| Term | Solver room | Audit room |
| --- | --- | --- |
| The two radial equations | `fun` inside `make`: [`solve.py` L100-L114](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/m13_1/returns/solver/solve.py#L100-L114), with the regular forms of $\sin F / r$ and $\sin 2F / r^2$ at [`solve.py` L65-L86](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/m13_1/returns/solver/solve.py#L65-L86) | `residual` inside `solve`: [`solve.py` L153-L160](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/m13_1/returns/audit/solve.py#L153-L160) |
| The conditions at the origin and at the edge | `bc` inside `make`: [`solve.py` L116-L139](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/m13_1/returns/solver/solve.py#L116-L139) | in `residual`: [`solve.py` L157-L159](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/m13_1/returns/audit/solve.py#L157-L159), with `tail_series` and `w_edge` at [`solve.py` L46-L85](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/m13_1/returns/audit/solve.py#L46-L85) |
| The five terms and $N$ | `functionals`: [`solve.py` L193-L198](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/m13_1/returns/solver/solve.py#L193-L198) | `energies`: [`solve.py` L190-L195](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/m13_1/returns/audit/solve.py#L190-L195) |
| The parts outside the box | `functionals`: [`solve.py` L205-L231](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/m13_1/returns/solver/solve.py#L205-L231) | `energies`: [`solve.py` L198-L206](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/m13_1/returns/audit/solve.py#L198-L206) |
| $E$ from the five terms | `functionals`: [`solve.py` L232](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/m13_1/returns/solver/solve.py#L232) | `energies`: [`solve.py` L207](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/m13_1/returns/audit/solve.py#L207) |
| The $\psi$ equation (`s` in the packet) | solved with the pair, rows 4 and 5 of `fun`: [`solve.py` L108-L110](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/m13_1/returns/solver/solve.py#L108-L110) | `level`, through `radial`: [`solve.py` L221-L225](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/m13_1/returns/audit/solve.py#L221-L225) and [`solve.py` L121-L130](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/m13_1/returns/audit/solve.py#L121-L130) |
| $\Lambda_\pi$, $\Lambda_{\mathrm{toroidal}}$ | `functionals`: [`solve.py` L200-L201](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/m13_1/returns/solver/solve.py#L200-L201) | `energies`, `level`: [`solve.py` L204](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/m13_1/returns/audit/solve.py#L204) and [`solve.py` L226-L227](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/m13_1/returns/audit/solve.py#L226-L227) |
| $K$ | `K_route1`, the difference of $E(t)$: [`solve.py` L246-L279](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/m13_1/returns/solver/solve.py#L246-L279) | `level`, the analytic form: [`solve.py` L231-L238](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/m13_1/returns/audit/solve.py#L231-L238) |
| The control, $c \to \frac{9}{10} c$ | `control`: [`solve.py` L380-L399](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/m13_1/returns/solver/solve.py#L380-L399) | `level` called with `cF=.9 * C` in `main`: [`solve.py` L334-L345](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/m13_1/returns/audit/solve.py#L334-L345) |

| Maintainers' side | Where |
| --- | --- |
| The integrals of the saved profiles | `integrals`: [`m13_1_compare_rooms.py` L83-L109](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/scripts/m13_1_compare_rooms.py#L83-L109) |
| The residuals of the three radial equations | `equation_residuals`: [`m13_1_compare_rooms.py` L116-L136](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/scripts/m13_1_compare_rooms.py#L116-L136) |
| $K$ by the maintainers' own Fourier kernel | `second_derivative_k`: [`m13_1_compare_rooms.py` L71-L80](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/scripts/m13_1_compare_rooms.py#L71-L80) |
| G1 to G5 | `judge`: [`m13_1_compare_rooms.py` L181-L257](https://github.com/openwave-labs/openwave/blob/08c53d1f2705892947bb82c79709dbf862ca061d/openwave/xperiments/m13_emergence/research/scripts/m13_1_compare_rooms.py#L181-L257) |
| G6: the author's values as transcribed, with file and field | `AUTHOR`, `OUTPUTS`: [`m13_1_g6_compare.py` L57-L79](https://github.com/openwave-labs/openwave/blob/main/openwave/xperiments/m13_emergence/research/scripts/m13_1_g6_compare.py#L57-L79) |
| G6: the pins, the comparison and the mutations | `open_room`, `check_author`, `compare`, `main`: [`m13_1_g6_compare.py` L82-L188](https://github.com/openwave-labs/openwave/blob/main/openwave/xperiments/m13_emergence/research/scripts/m13_1_g6_compare.py#L82-L188) |

## 3. Results, each beside its gate

G1 to G5 were judged by a script merged before the rooms opened, and are recorded in full in the [commitment](m13_1_commitment.md#2-the-checks-as-frozen).

| Check | Gate (relative unless stated) | Outcome |
| --- | --- | --- |
| Recompute | The maintainers' integrals of the saved profiles give back the reported values: $10^{-6}$, and $10^{-4}$ on $K$ | ✅ $1.4 \times 10^{-10}$, and $6.1 \times 10^{-9}$ on $K$ |
| Equations | $r^2$ times each radial equation met at the saved points within $10^{-4}$ (absolute) | ✅ $6.2 \times 10^{-9}$ |
| G1 | The two rooms agree: $10^{-6}$, and $10^{-4}$ on $K$ | ✅ $9.8 \times 10^{-13}$, and $6.1 \times 10^{-9}$ on $K$ |
| G2 | $\lvert N - 1 \rvert \le 10^{-6}$ | ✅ $1.0 \times 10^{-13}$ |
| G3 | The identities hold within $10^{-6}$ | ✅ $8.2 \times 10^{-13}$ |
| G4 | The last refinement in mesh and in box moves nothing by more than its tolerance | ✅ $2.1 \times 10^{-10}$ in mesh, $1.6 \times 10^{-13}$ in box |
| G5 | A solver with $c \to \frac{9}{10} c$ in the $F$ equation only is rejected | ✅ rejected in both rooms: scaling identity missed by $1/9$, as declared |
| G6 | The author's values at `e627fb6`: $10^{-6}$, and $10^{-4}$ on $K$ | ✅ all seven agree (next table) |

**The G6 numbers** ([`m13_1_g6_compare.json`](../data/m13_1_g6_compare.json)). The solver room's values decide; the others are shown beside them. The last three columns are relative differences from the author's value.

| Output | The author's value | The solver room's value | Solver | Audit | Second solver |
| --- | --- | --- | --- | --- | --- |
| Set A: $E$ | 26.75167515220882 | 26.75167528616485 | $5.0 \times 10^{-9}$ | $5.0 \times 10^{-9}$ | $5.0 \times 10^{-9}$ |
| Set A: $\Lambda_\pi$ | 0.9191949114963142 | 0.91919491152023 | $2.6 \times 10^{-11}$ | $2.5 \times 10^{-11}$ | $2.6 \times 10^{-11}$ |
| Set A: $\Lambda_{\mathrm{toroidal}}$ | 0.701638106498451 | 0.70163812821061 | $3.1 \times 10^{-8}$ | $3.1 \times 10^{-8}$ | $3.1 \times 10^{-8}$ |
| Set A: their sum | 1.6208330179947652 | 1.62083303973084 | $1.3 \times 10^{-8}$ | $1.3 \times 10^{-8}$ | $1.3 \times 10^{-8}$ |
| Set B: $E$ | 25.48946489238169 | 25.48946500371455 | $4.4 \times 10^{-9}$ | $4.4 \times 10^{-9}$ | $4.4 \times 10^{-9}$ |
| Set B: $E_2$ | 15.833275669689170 | 15.83327575399927 | $5.3 \times 10^{-9}$ | $5.3 \times 10^{-9}$ | $5.3 \times 10^{-9}$ |
| Set B: $K$ | 35.16288159602712 | 35.16288407048762 | $7.0 \times 10^{-8}$ | $7.6 \times 10^{-8}$ | $7.6 \times 10^{-8}$ |

| The author's source | Record and fields |
| --- | --- |
| Set A: [`P268` `results.json` L11-L25](https://github.com/vantasnerdan/emergence/blob/e627fb68cca78b54fb0bf9f22cd6f3396c600804/proposals/P268-resolved-core-quantum-spectrum/attempts/0001/results.json#L11-L25) | The `Omega: 0.0` record with the toroidal field: `E_tot`, `Lambda_pi`, `Lambda_toroidal`, `Lambda_full` |
| Set B: [`P264` `results.json` L95-L128](https://github.com/vantasnerdan/emergence/blob/e627fb68cca78b54fb0bf9f22cd6f3396c600804/proposals/P264-stage3-nonlinear-condensed-matter/attempts/0001/results.json#L95-L128) | The `R_max: 24.0` box: `E_tot_corr`, `E2 + E2_tail`, `shear_curv_fourier` |

The author's scripts form the energy as the sum of the positive terms, $E_2 + E_{m_\pi} + E_{\nabla\omega} + E_{m_V}$, which equals the $E$ of § 1 on a solution, by the second identity. The stiffness is likewise written with the solution's identities used.

The author's inequality, stiffness above twice the gradient energy, holds in every room: $K = 35.163$ against $2 E_2 = 31.667$.

**The mutations.** Forty-two altered inputs were tried and all were caught: every author value and every solver value moved by twice its tolerance in both directions, `E2` without its tail, a changed byte in each room's `results.json` and in each of the author's two files, and each transcribed value with its last digit replaced.

**A reading made after the comparison, not declared before it.** The differences that remain have an identified source, and it is not in the equations. The author's scripts start every radial integral at $r = 10^{-3}$ and not at zero ([`verify_p264.py` L303](https://github.com/vantasnerdan/emergence/blob/e627fb68cca78b54fb0bf9f22cd6f3396c600804/proposals/P264-stage3-nonlinear-condensed-matter/attempts/0001/verify_p264.py#L303), [`verify_p268.py` L237](https://github.com/vantasnerdan/emergence/blob/e627fb68cca78b54fb0bf9f22cd6f3396c600804/proposals/P268-resolved-core-quantum-spectrum/attempts/0001/verify_p268.py#L237)). What the integrals lose there follows from the behavior at the origin, $F = \pi - a r$, $\omega_0 = w_0$, $\psi = b r^2$, with $\rho = 10^{-3}$:

$$
\delta E = 2\pi a^2 \rho^3 + \frac{8\pi}{3} m_\pi^2 \rho^3 + \frac{2\pi}{3} m_V^2 w_0^2 \rho^3, \qquad \delta \Lambda_{\mathrm{toroidal}} = \frac{16\pi}{3} b^2 \rho^3, \qquad \delta N = \frac{2}{3\pi} a^3 \rho^3
$$

The first term of $\delta E$ alone is the loss in $E_2$. With $a$, $b$ and $w_0$ read from the solver room's saved profiles ([`m13_1_core_reading.json`](../data/m13_1_core_reading.json)):

| Quantity | Difference found (solver minus author) | Lost below $r = 10^{-3}$ |
| --- | --- | --- |
| Set A: $E$ | $1.3396 \times 10^{-7}$ | $1.3391 \times 10^{-7}$ |
| Set A: $\Lambda_{\mathrm{toroidal}}$ | $2.1712 \times 10^{-8}$ | $2.1714 \times 10^{-8}$ |
| Set B: $E$ | $1.1133 \times 10^{-7}$ | $1.1121 \times 10^{-7}$ |
| Set B: $E_2$ | $8.431 \times 10^{-8}$ | $8.403 \times 10^{-8}$ |
| Set A: the author's `B_err` | $1.1918 \times 10^{-8}$ | $1.1917 \times 10^{-8}$ |
| Set B: the author's `B_err` | $1.0378 \times 10^{-8}$ | $1.0378 \times 10^{-8}$ |

For $K$, the solver room's $\omega_0$ put through a rewriting of the author's quadrature (the same radial nodes, 1,200 points of $k$ from $10^{-3}$ to 30) gives 35.1628815955, the author's value to $1.4 \times 10^{-11}$ relative. $\Lambda_\pi$ loses only order $\rho^5$, and its difference is the smallest of the seven. The author's code was read for this and not run. The reading decides nothing: the verdict is the declared one above.

## 4. What was not computed

| Not done | Why it matters |
| --- | --- |
| The derivation of the $\psi$ equation and of the two inertia integrals from the rotating soliton | The packet states them. Agreement shows that they were evaluated alike, not that they are the right reduction |
| Any rotation, $\Omega \ne 0$, and the quantized rotor levels | Only the $\Omega = 0$ record was compared. The rotor lines and widths in the author's files were not |
| Stability beyond the one shear | $K > 0$ along one deformation is not a stability proof, and the author's breathing and three-dimensional spectra were not recomputed |
| Uniqueness of the solution | Three rooms reached the same solution, one of them from 24 starting profiles per set. That is not a proof |
| The author's own code | It is public and was not run. The comparison is with the numbers it stored |
| Other parameter sets | Two sets, toy ratios by the author's own words. No physical unit and no particle enters |
| An implementation by a different model family | All rooms are sessions of one model family, so an error common to them, in a part they transcribed alike, is not caught by G1. G6 is the check on that, since the author's numbers come from other code, whose own making was not examined |
| A `MODELS.md` cell | None moves. The gate allows the column's rows to be tested; it awards none |

**The claim this run earns** is a context-isolated independent-method reproduction, in the terms of [`CLEAN_ROOM_STANDARDS.md`](../../../../../dev_docs/CLEAN_ROOM_STANDARDS.md) § 1, and not a blind one. All three rooms recognized the model by name and none the parameter sets; all knew that $N = 1$ follows from the boundary conditions; none recalled any other value. The designer had seen the author's values before the run, and they are public.

## 5. Deviations

The ten deviations and disclosures of the rooms are in the [commitment](m13_1_commitment.md#4-deviations-and-disclosures), § 4. The one that shaped the run is the third room, opened because the solver room counted `N = 1` as recalled (§ 3 there). No value of the author was transcribed before the commitment merged ([#820](https://github.com/openwave-labs/openwave/pull/820)).

## 6. Minimal inspection set

| # | Artifact | What it is |
| --- | --- | --- |
| 1 | [`returns/audit/solve.py`](../m13_1/returns/audit/solve.py) | The audit room's implementation: the equations as a residual, the five terms, the inertias, the analytic $K$ |
| 2 | [`returns/solver/solve.py`](../m13_1/returns/solver/solve.py) | The solver room's implementation, by collocation, with $K$ by differences |
| 3 | [`m13_1_compare_rooms.py`](../scripts/m13_1_compare_rooms.py) | G1 to G5, frozen before the rooms opened |
| 4 | [`m13_1_g6_compare.py`](../scripts/m13_1_g6_compare.py) | G6: the transcription, the pins, the comparison, the mutations |

The rooms' scripts are returns, kept byte for byte, so they are not reshaped into a small module (requirement 3 of the [standard](../../../../../dev_docs/METHOD_NOTE.md)); § 1 is the equations and § 2 maps them into both. The receipt of what ran is [`m13_1_receipt.json`](../data/m13_1_receipt.json), written at close from the run's logs, which are not kept in the repository. The script behind the reading at the end of § 3 is [`m13_1_core_reading.py`](../scripts/m13_1_core_reading.py).

## 7. Audit record

Two independent agents, each on a different model from the writer and briefed to refute, audited the record on 2026-12-22: the commitment page before it merged, and this note with the comparison script, its output, the receipt and the close-out. No verdict changed.

| What the audits found | What was done |
| --- | --- |
| Commitment: 14 findings, the first that G2 reads the rooms' stated $N$ and not the maintainers' integral, as the page had said | Corrected before the merge, the maintainers' integral added beside it |
| This note: the mass term $E_{m_\pi}$ missing from the formula for $E(t)$. $K$ is unaffected | Added |
| This note: the remaining differences were placed on the author's side with too little support, and no figure was given for $K$. The auditor traced them to the lower limit of the author's integrals | The maintainers derived the loss in closed form, wrote the script that checks it, and replaced the paragraph in § 3 |
| The author's energy is a sum of positive terms, which the note did not say | Said in § 3 |
| The numbers of one room were given as those of the rooms; two roundings; one line number; the wording of one mutation; the receipt's fields | Corrected |
| The audit room expected $N = 1$, and the task document did not list as a deviation that it was not rerun | Listed |

The auditor recomputed every value and difference of G6 from fresh downloads of the author's files, tested the equations and identities of § 1 on the saved profiles of all three rooms, and walked the line ranges of § 2. The corrections were checked by the maintainers and not audited again.
