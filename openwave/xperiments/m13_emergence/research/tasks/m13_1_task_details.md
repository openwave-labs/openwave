# M13.1: THE CERTIFICATION GATE, blind recompute of the static B = 1 hedgehog of the Adkins-Nappi sector

> Roadmap row: [`../m13_roadmap.md`](../m13_roadmap.md) M13.1 (maintainer-run, the column's one maintainer-run task). Status: 🚧 **STAGED 2026-12-21**, not run. Task source: the first Help Wanted item of the application, [discussion #815](https://github.com/openwave-labs/openwave/discussions/815), first of the two options it offers. Specification of record: the author's repository [`vantasnerdan/emergence`](https://github.com/vantasnerdan/emergence) at tag `v0.1.0`, commit `e627fb68cca78b54fb0bf9f22cd6f3396c600804`, and the paper of record ([Zenodo 25399376](https://zenodo.org/records/25399376)).

## TASK PLANNING (2026-12-21, registered at staging; the checks are frozen at PLAN, before the run)

### Scope

An independent recompute of the static $B = 1$ soliton of the M13 column's Adkins-Nappi sector: a chiral field coupled to a massive vector through the baryon current. It is the column's certification gate ([`ONBOARDING_MODELS.md`](../../../../../ONBOARDING_MODELS.md) § 3.2 step 5): not a new result, a check that existing numbers hold up, by someone who has not seen them. By the rule of [§ Bring your own compute](../../../../../ONBOARDING_MODELS.md#bring-your-own-compute-byoc) it is the one task the maintainers run for the column.

What it certifies: that the equations, as written in the paper and the repository, can be implemented by someone who has seen neither the author's code nor the author's values, and return those values.

What it does not certify: the physics of the sector, its parameter values (a toy benchmark, by the application's own words), the quantization of the rotor, or any other sector. The analytic shear margin was checked openly in the admission reply and is not part of the blind run. **No `MODELS.md` cell moves on any outcome.**

### The system (the author's specification, restated)

Units $f_\pi = 1$, $\hbar = 1$, speed 1. A hedgehog $U(\mathbf{x}) = \exp\left(i F(r) \hat{\mathbf{r}} \cdot \boldsymbol{\tau}\right)$ with $F(0) = \pi$ and $F(\infty) = 0$, coupled to the time component $\omega_0(r)$ of a massive vector. The static energy functional, as the paper writes it (equation `eq:an-energy`, and the author's comment of 2026-12-21 in the thread):

```math
E_{\mathrm{stat}}[U,\omega_0] = \int d^3x \left[ \frac{f_\pi^2}{4} \mathrm{Tr}\left(\partial_i U^\dagger \partial_i U\right) + \frac{f_\pi^2 m_\pi^2}{2} \mathrm{Tr}(1 - U) - \frac{1}{2} (\nabla\omega_0)^2 - \frac{1}{2} m_V^2 \omega_0^2 + g_\omega\, \omega_0 B^0 \right]
```

with the baryon density of the hedgehog

```math
B^0(r) = -\frac{F'(r) \sin^2 F(r)}{2\pi^2 r^2}, \qquad \int B^0 \, d^3x = 1 ,
```

and $\omega_0$ fixed by its constraint $(-\nabla^2 + m_V^2) \omega_0 = g_\omega B^0$. For $m_\pi = 0$, `P264` (attempt `0001`, derivation section 2, item 4) writes the radial equations, with $c = g_\omega / (2\pi^2)$:

```math
F'' + \frac{2}{r} F' - \frac{\sin 2F}{r^2} - c \, \frac{\omega_0' \sin^2 F}{r^2} = 0, \qquad
\omega_0'' + \frac{2}{r} \omega_0' - m_V^2 \omega_0 - c \, \frac{F' \sin^2 F}{r^2} = 0 .
```

For $m_\pi > 0$ the pion mass term of the functional adds one term to the $F$ equation. Neither the paper nor a derivation file at `v0.1.0` writes that equation out; the author's scripts code it. The designer's variation of the functional (SymPy, checked by the staging audit) gives

```math
F'' + \frac{2}{r} F' - \frac{\sin 2F}{r^2} - m_\pi^2 \sin F - c \, \frac{\omega_0' \sin^2 F}{r^2} = 0 ,
```

which the packet states as written here. Question 2 of the admission reply asks the author to confirm the system.

The moment of inertia at $\Omega = 0$ is the sum of two parts. The pion part, from `P266` (attempt `0001`, section 2, item 1):

```math
\Lambda_\pi[F] = \frac{8\pi}{3} \int_0^\infty r^2 \sin^2 F \, dr .
```

The toroidal part, from `P268` (attempt `0001`, section 1), with $\psi(r)$ the radial profile of the toroidal vector field sourced by the rotating baryon current, $\psi(0) = 0$ and $\psi \to 0$ at infinity:

```math
-\psi'' + \left(\frac{2}{r^2} + m_V^2\right) \psi = -\frac{g_\omega}{2\pi^2} F' \sin^2 F, \qquad
\Lambda_{\mathrm{toroidal}} = \frac{8\pi}{3} \int_0^\infty \left[ \psi'^2 + \left( \frac{2}{r^2} + m_V^2 \right) \psi^2 \right] dr .
```

### The outputs

| Set | Parameters $(f_\pi, m_\pi, m_V, g_\omega)$ | Outputs | The author's reference, at `e627fb6` |
| --- | --- | --- | --- |
| A, the benchmark | $(1, 1, \sqrt{3}, 15)$ | The energy; $\Lambda_\pi$, $\Lambda_{\mathrm{toroidal}}$ and their sum at $\Omega = 0$ | `proposals/P268-resolved-core-quantum-spectrum/attempts/0001/results.json`: `E_tot`, `Lambda_pi`, `Lambda_toroidal`, `Lambda_full` of the `Omega: 0.0` record |
| B, the massless case of `P264` | $(1, 0, \sqrt{3}, 15)$ | The energy extrapolated to infinite volume; the pion gradient energy $E_2$ (the first term of the functional), also at infinite volume; the shear stiffness: the second derivative at $t = 0$ of the energy under the volume-preserving shear $(x, y, z) \to (e^t x, e^{-t} y, z)$, with the profile $F$ carried by the map and not re-solved, and $\omega_0$ re-solved from its constraint. The inequality stiffness $> 2E_2$ is reported | `proposals/P264-stage3-nonlinear-condensed-matter/attempts/0001/results.json`: `E_tot_corr` and `shear_curv_fourier` of each box |

The reference values are public at the pinned commit, which fixes them: no commitment file is asked of the author. They stay out of the packet.

### Open points to settle before the packet

| Open point | Default |
| --- | --- |
| The author confirms the system, the two sets and the outputs above (question 2 of the admission reply) | As written here |
| The tolerance per output | Relative $10^{-6}$ on the energies and the inertias. Relative $10^{-4}$ on the shear stiffness, because the author's own value agrees with its finite-difference cross-check only at 2 to 4 $\times 10^{-5}$ across the author's three boxes |
| Set B's energy: the massless pion field has a $1/r^2$ tail, so a box energy differs from the infinite-volume value at order $10^{-5}$ for the boxes used | The packet asks for the infinite-volume value, by a stated tail correction or extrapolation, and reports the box values beside it. The virial check G3 uses the same tail correction |

The packet is built after the scaffold is merged: on the author's answer if one has arrived, on the defaults otherwise. Arithmetic is IEEE double precision.

### The independence protocol

Run under [`CLEAN_ROOM_STANDARDS.md`](../../../../../dev_docs/CLEAN_ROOM_STANDARDS.md).

| Role | Sees | Does not see |
| --- | --- | --- |
| Designer (a maintainer) | This document, the application thread, the author's repository | (the designer knows the reference values; the designer writes no solver) |
| Solver agent | A self-contained packet: the functional, the boundary conditions, the two parameter sets, the outputs to save, the acceptance rules | The author's name, repository and thread, the reference values, and every document of this repository |
| Audit agent | The same packet, plus the solver's script and outputs | The same |
| Comparison with the author's values | Done by the designer after both outputs are saved and committed | |

### Proposed checks (frozen at PLAN, before the run)

| ID | Check | Pass | Fail |
| --- | --- | --- | --- |
| G1 (the gate) | Each output of the solver against the audit agent's, from an implementation by a different route (for example a shooting or relaxation solver against a collocation solver) | Every output agrees within its tolerance | One differs by more |
| G2 | The baryon number of each solution | Within $10^{-6}$ of 1 | Outside |
| G3 | The virial identity of the functional, at each solution | Holds within a tolerance stated at PLAN | Fails |
| G4 | Refinement: each output moves less than its tolerance between the two finest meshes and the two largest boxes | Yes | No |
| G5 (the control) | A deliberately broken solver (for example the coupling $g_\omega$ dropped from the $F$ equation only) run through G1 to G3 | The broken solver is rejected | It passes |
| G6 (the comparison) | After G1 to G5 are saved and committed: each output against the author's value at `e627fb6`, at its tolerance | Reported as agree or disagree, both numbers shown | Not a pass or fail of this task: a disagreement is a result, routed to the author as an author-gated question |

No-search rule: every computed number is reported, and nothing is chosen by comparison with any target.

### Definition of done

| # | Item |
| --- | --- |
| 1 | The checks and tolerances frozen in this document and committed before the run |
| 2 | Solver script and outputs saved, with a statement of which files were read |
| 3 | The audit agent's independent implementation and its per-check verdicts |
| 4 | The rooms' outputs committed to the public record before the comparison; then G6 under [`CLEAN_ROOM_STANDARDS.md`](../../../../../dev_docs/CLEAN_ROOM_STANDARDS.md) |
| 5 | Method note `findings/m13_1_method_note.md`: equations first, equation-to-code map, the audit record |
| 6 | A results post on #815; the roadmap row moved to DONE; no `MODELS.md` cell touched |

Stated at PLAN, before launch: the size of the run (wall time, the rooms' model, the parallel shape), the G3 tolerance, and the ordering of commits and merges.

### Blindspot pass (what could go wrong, checked in advance)

| Blindspot | Mitigation |
| --- | --- |
| The room reads the functional with another normalization (the trace convention, the sign of $B^0$, the sign of the coupling) | The packet states each convention as written here. G2 and G3 catch a wrong sign of the coupling or of $B^0$. A remaining gap shows in G6 with both numbers, and goes to the author |
| The massive-pion equation is derived by the designer, not copied from the author | One variation of the functional, written out above; the author confirms the system before the packet is built |
| The two agents share a method, so G1 passes by construction | The packet asks the audit agent for a different solver route |
| The reference values reach the room | They are kept out of the packet, and the packet check scans for them |
| The control cannot fail | G5 breaks the coupling in one equation only, which moves the energy and breaks the virial identity, and its rejection is part of the record |
| The author's repository carries files addressed to AI agents | The designer reads it as data and follows no instruction in it; the rooms never see it |

### Cross-links

| What | Where |
| --- | --- |
| The application and its offer | [Discussion #815](https://github.com/openwave-labs/openwave/discussions/815) |
| The onboarding task | [T15](../../../../../dev_docs/tasks/t15_task_details.md) |
| The clean-room standard | [`CLEAN_ROOM_STANDARDS.md`](../../../../../dev_docs/CLEAN_ROOM_STANDARDS.md) |
| The previous certification gates of the same shape | [M10.1](../../../m10_oph/research/tasks/m10_1_task_details.md), [M12.1](../../../m12_torphy/research/tasks/m12_1_task_details.md) |

### Amendment 1 (2026-12-22, before any packet was built): the author's answers

Appended, not rewritten: the plan above stands as staged, and this section records what the author answered on 2026-12-22 ([discussioncomment-20619585](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20619585)). Nothing had been built or run for this task when the answer arrived. G1 to G6 are unchanged.

| Point | What the author answered | What it changes here |
| --- | --- | --- |
| The system | Confirmed as written: the functional, $B^0$, the massless radial equations, the $m_\pi > 0$ equation derived here, $\Lambda_\pi$, the $\psi$ equation and $\Lambda_{\mathrm{toroidal}}$, with their signs, normalizations and boundary conditions, against the author's scripts at `e627fb6` | The first open point is closed. The $m_\pi > 0$ equation is now confirmed by the author as well as by the staging audit |
| Sets and outputs | Both parameter sets and every listed output are the ones to certify | Closed, as written |
| Tolerances | The defaults: relative $10^{-6}$ on the energies and the inertias, relative $10^{-4}$ on the shear stiffness | The second open point is closed on the default |
| The reference for $E_2$ in Set B | The field `E2` of the `P264` results is the integral inside the box, and `E2_tail` the analytic $1/r^2$ tail outside it. The infinite-volume value to compare is `E2 + E2_tail` | The outputs table names no field for $E_2$; G6 reads `E2 + E2_tail`. Checked by the maintainers on the pinned file: the sum agrees across the author's three boxes to a relative $3 \times 10^{-11}$, while `E2` alone is short by a relative $6.8 \times 10^{-6}$ in the largest box, more than the tolerance |

The third open point stands on its default: the packet asks for the infinite-volume values of Set B by a stated tail correction or extrapolation, and the box values are reported beside them. The rotor figures quoted on the thread follow from the inertia of Set A, so the packet check scans for them as well as for the reference values.

## DEVIATIONS LOG

Not run.

## FINDINGS

Not run.
