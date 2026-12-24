# M13.1: THE CERTIFICATION GATE, blind recompute of the static B = 1 hedgehog of the Adkins-Nappi sector

> Roadmap row: [`../m13_roadmap.md`](../m13_roadmap.md) M13.1 (maintainer-run, the column's one maintainer-run task). Status: ✅ **CLOSED 2026-12-22**: the author's seven values are reproduced ([method note](../findings/m13_1_method_note.md), [commitment](../findings/m13_1_commitment.md), [review](#task-review-2026-12-22)). Task source: the first Help Wanted item of the application, [discussion #815](https://github.com/openwave-labs/openwave/discussions/815), first of the two options it offers. Specification of record: the author's repository [`vantasnerdan/emergence`](https://github.com/vantasnerdan/emergence) at tag `v0.1.0`, commit `e627fb68cca78b54fb0bf9f22cd6f3396c600804`, and the paper of record ([Zenodo 25399376](https://zenodo.org/records/25399376)).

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

### Amendment 2 (2026-12-22, before launch): what the plan left to be stated at PLAN

Appended, not rewritten. The plan above left the size of the run, the tolerance of G3 and the ordering of commits and merges to be stated before launch; they are stated here, with the packet and the scripts that judge the returns. G1, G2, G4 and G6 are unchanged. G3 receives its identities and its tolerance. G5 changes its example, for the reason given below, and is judged on G2 and G3 only: the two rooms' controls solve the same changed system and agree with each other, so G1 says nothing about a control. Two checks on the saved profiles are added, the recompute and the equations. Of the two ways the plan allowed for the part of set B outside the box, the packet asks for the tail correction. The claim a run of this kind can earn is the standard's § 1: a context-isolated independent-method reproduction. "Blind" in this document is the onboarding guide's word for that, and no stronger claim. The reduction of the rotating problem to the equation for $\psi$ and the two inertia integrals is stated to the rooms and not derived by them, so the run does not certify it.

**The rooms.**

| Item | Value |
| --- | --- |
| Rooms | Two, headless, launched with [`clean_room_launch.sh`](../../../../../dev_docs/utils/clean_room_launch.sh) under [`CLEAN_ROOM_STANDARDS.md`](../../../../../dev_docs/CLEAN_ROOM_STANDARDS.md) § 3.4: the solver room, then the audit room. The audit room receives three of the solver's files in a `solver/` folder at its launch (`solve.py`, `results.json`, `profiles.json`; not its report or manifest), hashed and scanned for names first, and must save its own step one before opening them |
| Model | `claude-opus-5-6` in both rooms, passed to the launch script explicitly |
| Interpreter | The platform's dedicated room environment: Python 3.12 with `numpy` 2.5.3, `scipy` 1.18.1, `sympy` 1.14.0 and `mpmath` 1.3.0, and no other project installed |
| Before the first launch | The canary pair of the standard's § 3.3, since the client may have been upgraded since the last run, and the launch script in its setup-only mode |
| Shape | The rooms run in sequence by design, since the audit room reads the solver's returns. Inside a room, one process: the solves are ordinary differential equations in one variable, and the largest integral is over three dimensions of a smooth function. No parallel pool and no GPU |
| Size | Each room session is expected to take under ninety minutes, and the whole run, copy-out included, under four hours of wall time |

**The packet.** Four files under [`../m13_1/packet/`](../m13_1/packet/): `TASK.md`, `TASK_AUDIT.md` and their two opening prompts, checked by [`../scripts/m13_1_packet_check.py`](../scripts/m13_1_packet_check.py) (output [`../data/m13_1_packet_check.json`](../data/m13_1_packet_check.json)): a withheld-word scan, a list of the only integers allowed, no decimal literal, no hash-like run, no negative power, no value given for $N$, no relation between the terms, and fourteen planted violations, each caught by its own rule. A hint in other words could pass a scan; the plan's audit read the packet for such hints. The packet gives the functional in three dimensions, the constraint, the spherical form, the radial equations as the plan above writes them, the two sets, the outputs and the accuracy to aim for. It asks the room to check the radial equations against the functional before using them.

| Withheld from both rooms | Why |
| --- | --- |
| The names of the framework, its author, this platform, the column and the model of the literature | The implementers work from the written system alone |
| The physical reading of every field, term and output (they appear as `U`, `w`, `s`, `T1` to `T5`, `I_a`, `I_b`, `K`) | A structural hint is a target by another route |
| The reference values, the tolerances of G1 and G6, and that a comparison with an outside value follows | The comparison is the designer's, after the commitment |
| The value $N = 1$, the identities of G3, and the inequality on the stiffness | They are checks on the returns, so a room is not told them |

A room can derive the identities of G3 on its own, or recognize the model; its manifest states what it recognized or recalled. The packet tells the room three things: that $F$ falls steadily from $\pi$ to zero, which selects the branch; that in set B it falls as a power of $r$; and that the energy terms and $N$ can show a solver to be broken.

The two routes: the solver room solves by collocation on an adaptive mesh and differences the energy along the shear; the audit room is told to use neither, and to take the second derivative analytically.

**The control of G5.** The plan's example, the coupling dropped from the $F$ equation only, cannot be run. Without that term the $F$ equation is the stationarity condition of $E_2 + E_{m_\pi}$ alone, whose scaling identity $E_2 + 3 E_{m_\pi} = 0$ has no solution with $F(0) = \pi$ and $F(\infty) = 0$, so a solver would return nothing and the control would test only that it fails to converge. The control keeps the coupling and gets it wrong: in the $F$ equation, and only there, $c$ is replaced by $\frac{9}{10} c$. The changed pair is the stationary pair of the printed system at the coupling $g_\omega \sqrt{9/10}$, with $\omega_0$ divided by $\sqrt{9/10}$, so a solution is expected. Its signature is declared now: $N$ and the constraint identity hold, and the scaling identity of the printed functional is missed by $1/9$ of its left side, against a tolerance of $10^{-6}$.

**How the returns are judged.** [`../scripts/m13_1_compare_rooms.py`](../scripts/m13_1_compare_rooms.py), written before any room opens, reads the returns and judges G1 to G5.

| Check | As the script applies it |
| --- | --- |
| Recompute (added here) | The maintainers' own integrals of each room's saved profiles give back its stated numbers: relative $10^{-6}$ on the energy, its five terms, $N$ and the two inertias, $10^{-4}$ on the stiffness, which is recomputed from the maintainers' own derivation of its Fourier kernel. The stated energy equals the sum of the stated terms within a relative $10^{-9}$, and the last mesh and box levels are the reported values |
| Equations (added here) | The radial equations of $F$, $\omega_0$ and $\psi$, each multiplied by $r^2$, hold at the saved points within $10^{-4}$, two points at each end left out. This is the check that a saved profile is a solution, which no integral shows |
| G1 | Relative $10^{-6}$ on $E$, $\Lambda_\pi$, $\Lambda_{\mathrm{toroidal}}$ and their sum (set A) and on $E$ and $E_2$ (set B); relative $10^{-4}$ on the stiffness |
| G2 | $\lvert N - 1 \rvert \le 10^{-6}$ in both sets |
| G3 | Identities at each solution, relative $10^{-6}$ each: scaling, $E_2 + 3 E_{m_\pi} = E_{\nabla\omega} + 3 E_{m_V}$, and the constraint, $E_{\mathrm{int}} = 2 (E_{\nabla\omega} + E_{m_V})$; and in set A the one the $\psi$ equation gives, $\Lambda_{\mathrm{toroidal}} = -\frac{8\pi}{3} \frac{g_\omega}{2\pi^2} \int_0^\infty \psi F' \sin^2 F \mathrm{d}r$, on the saved profiles. In set B, $E_2$ carries the part outside the box, as the plan asks |
| G4 | Every output of each room moves by less than its G1 tolerance between its two finest meshes, and between its two largest boxes |
| G5 | Each room's broken solver returns finite numbers and fails G2 or one of the first two identities of G3. A number that is not finite leaves G5 open. Whether the signature is the declared one is reported beside the verdict |

Its self-test builds returns from a trial profile made to satisfy the identities, with the amount by which $F$ misses its equation carried as a known force: the clean set passes, each planted defect turns exactly the expected checks red, a change inside a tolerance does not, and a finite wrong control is rejected. The plan's audit solved the packet by both routes, and its two solutions pass every check, with residuals of the equations at most $2.5 \times 10^{-8}$; their values were not compared with the author's. The Fourier kernel of the stiffness agrees with a direct second difference there. After copy-out the designer reruns each room's `./py solve.py` once inside that room's own sandbox and requires the regenerated numbers to match the returned ones within a tenth of the G1 tolerances, with the same pass or fail on G2 to G5.

**G6, declared now.** After the commitment has merged, the designer transcribes the author's values at `e627fb6` and compares the solver room's numbers with them; the audit room's are shown beside them.

| Output | The author's field | Tolerance (relative) |
| --- | --- | --- |
| Set A: $E$, $\Lambda_\pi$, $\Lambda_{\mathrm{toroidal}}$, their sum | `E_tot`, `Lambda_pi`, `Lambda_toroidal`, `Lambda_full` of the `Omega: 0.0` record that includes the toroidal field, in the results of `P268` | $10^{-6}$ |
| Set B: $E$ | `E_tot_corr` of the largest box, $R = 24$, in the results of `P264` | $10^{-6}$ |
| Set B: $E_2$ | `E2 + E2_tail` of the same box | $10^{-6}$ |
| Set B: the stiffness | `shear_curv_fourier` of the same box | $10^{-4}$ |

The comparison script is written after the commitment and carries mutations on both sides. The author's energy and stiffness are written with the identities of a solution already used, so they equal the packet's definitions on a solution only; the author's own residuals are far inside the tolerances. The inequality stiffness $> 2 E_2$ is reported from the rooms' numbers. The author's values have been public since before the run and the designer has seen them; the rooms have no network.

**Ordering, declared before launch.** No deviation from [`CLEAN_ROOM_STANDARDS.md`](../../../../../dev_docs/CLEAN_ROOM_STANDARDS.md) § 14: each merged change lands before the next step begins.

| # | Merged change or step | Before |
| --- | --- | --- |
| 1 | This amendment, the packet, the packet check and its output, the comparison script | the rooms open |
| 2 | The rooms run | |
| 3 | The commitment: both rooms' returns, their hashes, the environment records, the manifests, the transcript checks, and G1 to G5 by the comparison script | any transcription of the author's values |
| 4 | The adjudication: G6, the method note, the roadmap row | the results post on [discussion #815](https://github.com/openwave-labs/openwave/discussions/815) |

**Read before any gate, declared now.**

| Event | Reading |
| --- | --- |
| The audit room's transcript shows a file in `solver/` read before its step one was saved, or a step-one file changed after | G1 is not independent: reported so, and a new audit room runs from the same packet |
| Both rooms used the same route for the boundary-value problem or for the stiffness | G1 is not independent for the outputs concerned, with the same remedy |
| A room reports that the printed radial equations do not follow from the functional | A finding about the specification, checked by the designer and routed to the author. The run continues on the printed equations |
| A room finds more than one solution, or none, on the branch the packet names | Reported as found; no solution is picked by its values, and G6 waits until the branch is settled with the author |
| G1 fails | No value is taken from either room. The designer reads both scripts; a rerun is a new room from the same packet, and both runs are reported |
| G2, G3, G4 or the equations check fails in one room | That room's numbers are not used until the cause is found, and the failure is reported |
| The recompute fails while G1 passes | The saved profiles and the stated numbers do not belong together, or the maintainers' integrals are wrong: the fault is found before the commitment. A change to the frozen script is a dated amendment that shows the change, and the verdicts of both versions are reported |
| The control does not converge | Reported; G5 is then open, not passed |
| The control is rejected with another signature than the declared one | Reported as not the control the packet asked for, and that room's `solve.py` is examined |
| The names scan of the solver's three files finds something | A name from the literature is recorded and the files go over unchanged, since the audit room's step one is saved first. A name of the framework, its author or this platform voids the solver room |
| A return is missing, malformed or carries an extra text field, or a room does not finish | No return is repaired by hand. Reported, and a new room runs from the same packet; the audit room waits for a complete solver room |
| The designer's rerun of a room's `solve.py` does not regenerate its numbers | That room's numbers are not used until the difference is explained, and the event is logged |
| A manifest says the room recognized the system or recalled a requested value | Recorded and disclosed with the results. A recalled value makes that room's agreement on that output no evidence, and a new room runs |
| An error that keeps $N$, the identities and the equations | Not exercised by a control. The printed equations being the wrong ones is not visible to these checks; the author confirmed them on 2026-12-22 |
| The two rooms agree and the author's value differs | A result: both numbers shown, and the difference goes to the author as a question |

**Teardown.** The transcripts are hashed and kept outside the repository. The rooms are deleted after the write-up, as the standard's § 10 asks, with the two harness folders named after each path.

## DEVIATIONS LOG

| # | Date | Deviation |
| --- | --- | --- |
| 1 | 2026-12-22 | A third room ran. The solver room's manifest counts `N = 1` as recalled, and the events table above asks for a new room in that case. The second solver room ran from the same packet; the first stays the room of record, a choice logged before the second opened ([commitment](../findings/m13_1_commitment.md) § 3) |
| 2 | 2026-12-22 | That room ran beside the audit room, not in sequence. Neither depends on the other |
| 3 | 2026-12-22 | The rooms' `profiles.json` files are over the repository's 1 MB cap, so they are published compressed, with the hash of the uncompressed bytes |
| 4 | 2026-12-22 | No second audit room ran, although the audit room also expected `N = 1`. Decided after its manifest was read: the value follows from the boundary conditions printed in the packet, so a new room would know it too ([commitment](../findings/m13_1_commitment.md) § 3) |

The smaller deviations and disclosures of the rooms are in the [commitment](../findings/m13_1_commitment.md) § 4.

## FINDINGS

**The rooms (2026-12-22).** G1 to G5, the recompute and the equations check all hold, judged by the script merged before the rooms opened. Two implementations by different routes agree within a relative $10^{-12}$ on the energies and inertias and $6.1 \times 10^{-9}$ on the stiffness, and both reject their control with the declared signature. The numbers, the hashes and the disclosures are in the [commitment](../findings/m13_1_commitment.md).

**The comparison (2026-12-22).** Run after the commitment merged ([#820](https://github.com/openwave-labs/openwave/pull/820)), by [`m13_1_g6_compare.py`](../scripts/m13_1_g6_compare.py) with 42 mutations, all caught. The solver room agrees with the author on all seven outputs: within a relative $3.1 \times 10^{-8}$ on the energies and inertias (tolerance $10^{-6}$) and $7.0 \times 10^{-8}$ on the stiffness (tolerance $10^{-4}$). The table is in the [method note](../findings/m13_1_method_note.md) § 3.

## TASK REVIEW (2026-12-22)

Task Duration: 00:35 (from 2026-12-22 15:24 to 15:59 EST)
Usage Cap Triggered: NO

Approved by the maintainer with the merge of the change that carries this review.

| Result | Outcome |
| --- | --- |
| ✅ G1 to G5 | Hold, by a script merged before the rooms opened; committed in [#820](https://github.com/openwave-labs/openwave/pull/820) before the comparison |
| ✅ G6 | Agree on all seven outputs, at 30 or more times inside the tolerance |
| ✅ The control | Rejected in every room, with the declared signature |
| ✅ Record | Method note, comparison script and output, receipt, the returns of three rooms |

| Issue | Handling |
| --- | --- |
| ⚠️ The solver room counted `N = 1` as recalled | A second solver room ran, as the plan asks, and agrees. The audit room also expected `N = 1` and was not rerun. The plan's rule makes no exception for a value that follows from the boundary conditions printed in the packet |
| ⚠️ All rooms recognized the model by name | Disclosed. None recognized the parameter sets or recalled another value |
| ✅ Two adversarial audits, of the commitment page and of the method note | No verdict changed; every finding folded in or answered |

Deviations from plan: the log above.

Action needed: the results post on [discussion #815](https://github.com/openwave-labs/openwave/discussions/815) and the teardown of the rooms, both after the merge. Later rows are the author's.

**Scope**: the static soliton at two parameter sets; it certifies the written radial equations and observables against the author's stored numbers, and not the sector's physics, the reduction to the two inertia integrals, the quantized rotor or any cell.

**Findings.** Clean rooms given neither the author's code nor the values reproduced the author's energies and inertias to within $3.1 \times 10^{-8}$ and the shear stiffness to within $7.7 \times 10^{-8}$ (the room of record, $7.0 \times 10^{-8}$). The remaining differences come from the lower limit of the author's integrals, $r = 10^{-3}$, a reading made after the comparison ([method note](../findings/m13_1_method_note.md) § 3). No `MODELS.md` cell moves.

**Research docs created/updated.**

| Doc | Role |
| --- | --- |
| [`m13_1_task_details.md`](m13_1_task_details.md) | This record: the plan, the amendments, the findings, this review |
| [`m13_1_commitment.md`](../findings/m13_1_commitment.md) | The rooms' returns and G1 to G5, before the comparison |
| [`m13_1_method_note.md`](../findings/m13_1_method_note.md) | The equations, the code map, G1 to G6, what was not computed, the audit record |
| [`m13_1_g6_compare.py`](../scripts/m13_1_g6_compare.py), [`m13_1_g6_compare.json`](../data/m13_1_g6_compare.json) | G6 and its output |
| [`m13_1_core_reading.py`](../scripts/m13_1_core_reading.py), [`m13_1_core_reading.json`](../data/m13_1_core_reading.json) | Where the remaining differences come from |
| [`m13_1_receipt.json`](../data/m13_1_receipt.json) | What ran |
| [`m13_roadmap.md`](../m13_roadmap.md) | The row in DONE |

**Results post (2026-12-22).** The results of this task were posted on [discussion #815](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20637855) on 2026-12-22.
