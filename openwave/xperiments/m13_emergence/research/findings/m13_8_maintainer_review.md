# M13.8 maintainer review: the gates recomputed from the raw records, four rows moved to partial, the charge row left where it is

> Task: [M13.8](../tasks/m13_8_task_details.md). The author's record is the
> [method note](m13_8_method_note.md). This note is the maintainers' side: every gate of the four
> row groups recomputed from the raw records by an AI agent's own script, the second runs read,
> the author's record checked, and the decisions on five rows, made at the merge of
> [#856](https://github.com/openwave-labs/openwave/pull/856) on 2026-12-27.
>
> **Verdict.** Every number of the author's record that we recomputed agrees, two percentages
> of one table apart, and the registered verdicts are the ones the plan gives: PASSES ON P282
> BENCHMARK for Rows 13 and 14, INCONCLUSIVE, NUMERICS for Row 16 and AUDIT CONFLICT,
> UNRESOLVED for Row 17, all on the first pass, and INCONCLUSIVE, NUMERICS for Row 1 on the
> first pass and on its refinement. Rows 13, 14, 16 and 17 move to partial. Row 1 stays not
> yet tested.
>
> **Scope**: classical solitons of baryon number 1 to 4 of the pinned `v0.2.1` action
> ($`\pi + E_4 + \omega`$, no baryon or nuclear quantity fitted), their static currents and
> energies, and short free evolutions; it licenses "a one-baryon state with a positive-core,
> negative-shell neutron profile, a bound two-baryon state with a positive quadrupole, and a
> falling energy per baryon up to four, all at the classical level, the moment ratio within
> $`1.2\,\%`$ of its measured value and the other magnitudes off by $`17\,\%`$ to a factor of
> 52" and does not license a three-quark composite, the neutron heavier than the proton, exact
> masses, a deuteron or a nucleus at the measured binding, nuclear levels, halo nuclei, the
> electron's unit of charge, or any other row.

## 1. The registered verdicts

The plan scores each of four row groups apart, on the first pass unless section 5 gives a
second one. Our script,
[`m13_8_maintainer_recompute.py`](../scripts/m13_8_maintainer_recompute.py), walks every clause
of section 3 from the wording of the page on the raw records. It does not start from the
author's verifier. Its output is
[`m13_8_maintainer_recompute.json`](../data/m13_8_maintainer_recompute.json). The clause counts
are those of our enumeration, here on the record of the first pass.

| Group | Integrity clauses (missed) | Audit clauses (missed) | Physical clauses (missed) | Verdict of the first pass |
| --- | --- | --- | --- | --- |
| Rows 13 and 14 | 31 (0) | 18 (0) | 18 (0) | Priority 3, PASSES ON P282 BENCHMARK |
| Row 16 | 115 (2) | 26 (2) | 49 (0) | Priority 1, INCONCLUSIVE, NUMERICS |
| Row 17 | 80 (0) | 25 (1) | 49 (0) | Priority 2, AUDIT CONFLICT, UNRESOLVED |
| Row 1 | 157 (20) | 34 (5) | 46 (5) | Priority 1, INCONCLUSIVE, NUMERICS |

These are the verdicts of the author's note. The misses of Rows 16 and 17 are the ones it
lists. Those of Row 1 are in the note and in the summary of the first pass, but for two
comparisons of the audit with the unwound primary run, the bridge check and the released
state, which our enumeration adds.

| Group | What missed on the first pass |
| --- | --- |
| Row 16 | On the fine grid one of the two $`B = 2`$ seeds (`seed_sep11`) stopped at a relative gradient of $`2.64\times 10^{-4}`$, limit $`10^{-4}`$. The static unbound control returned energies of $`10^{-12}`$ on the primary and on the audit solver: no soliton, so no test. The audit solver's kicked run read a tangency defect of $`1.76\times 10^{-4}`$, limit $`10^{-5}`$ |
| Row 17 | The audit solver's kicked $`B = 4`$ run read a tangency defect of $`2.35\times 10^{-4}`$, limit $`10^{-5}`$. Every primary clause holds |
| Row 1 | The gradient check read $`1.0\times 10^{-3}`$, limit $`10^{-8}`$. On the coarse static grid ($`80^3`$) the constrained path lost its charge: the forward ladder is at degree 0 from separation $`0.8`$ along $`z`$ and from $`1.0`$ along the diagonal, its energy falling toward zero, the backward ladder is at vacuum at every separation, with energies of $`5\times 10^{-8}`$ or less, and the released state went to vacuum too. The audit's static values then stand against a primary run that had unwound. Four kicked runs read pre-projection defects of $`1.8\times 10^{-5}`$ to $`5.3\times 10^{-5}`$, limit $`10^{-5}`$, and the two kicked audit runs tangency defects of $`7.9\times 10^{-4}`$ and $`1.9\times 10^{-3}`$ |

Three readings of the page go with these verdicts.

**A limit the gate cell does not name.** Section 2.3 asks for two toroidal checks: the moment
computed from its source equal to the moment computed from its energy, and the identity for
the $`r^2`$-weighted difference. The gate cell puts "toroidal wrong-radius & `entry_801`
identities" under $`10^{-8}`$. We read that as the second check and the `entry_801` identity:
the canonical page uses "toroidal wrong-radius" for that one discriminator. The first equality
then has no limit on the page. The author's verifier, pinned before any run, reads it against
$`10^{-5}`$. As coded it stands at $`1.73\times 10^{-7}`$ in both boxes and under both of our
quadrature rules. That figure is the boundary term $`\tfrac{8\pi}{3}\,\psi\psi'`$ at the inner
end of the grid, $`r = 10^{-3}`$, which the coded form leaves out: with it the equality holds
to $`6\times 10^{-13}`$. The case for the other reading: section 2.3 puts both checks in one
bullet whose title carries "wrong-radius", the gate cell says "identities" in the plural, and
section 4 says that no clause falls into an unnamed gap. Under that reading the first equality
as coded would miss $`10^{-8}`$ and the group would be Priority 1. Both readings are in the
Deviations Log.

**The second run of Row 1 is the refinement of section 5.** Section 5 gives a group one
optional second scored pass, as a refinement of spacing, time step or box size after a
Priority 1 miss of that kind, and then "`pass 2` gives the registered verdict". The author
announced Row 1's second run on the plan's thread, before its launch, as the "single permitted
§ 5 `pass 1 -> pass 2` discretization refinement", and the code runs it behind a switch named
`--pass2-row1`. Our comment on that thread, posted after that announcement and before the
results pull request, read such a run as the second pass if the first had missed on spacing, time step or
box size, and left two points to this review. The first pass did miss on the coarse spacing
and on a bound that depends on the time step. On the first point, uniformity, this is what
moved and what did not. The static ladder of the primary went from $`80^3`$ and $`120^3`$ to
$`100^3`$ and $`128^3`$, and the audit's static runs to $`100^3`$. The kicked runs kept their
grids and changed the time step only, from a factor of $`0.20`$ to $`0.10`$ on the primary and
from $`0.16`$ to $`0.10`$ on the audit. The primary's kicked runs start from the static states
of the first pass and the audit's from its new $`100^3`$ state, which the note discloses. We
read that as one new ladder for the group, with that difference of starting states. On the second, the
correction of the audit solver carried by the same commit: it is one line of the audit's time
step, and it changes no equation of the plan, no observable formula and no gate threshold;
the gradient check moved to a perturbed field, which is where section 1 puts it. So we read
the run as the second pass: the registered verdict of Row 1 is Priority 1, given by that
pass, with the first pass disclosed; the group "stops", and a further attempt at Row 1 is a
new registration. The note's table places the run under a heading that says "NOT § 5 Pass 2"
and gives all four verdicts as scores of the first pass, citing our comment; that comment set
the second runs of Rows 16 and 17 outside section 5 and read Row 1's on the condition above.
Under the note's wording the one refinement would still be open; the verdict is Priority 1
either way.

**The seven readings of the approval of the plan.** None of them decided a verdict: no primary
arm has an event, on any rung, in the audit or in the halving; every control reaches its event
in time; and no audit value sits near a limit that the primary run meets.

## 2. The second runs, recomputed

One commit, `e5007432`, was made after the first pass was known and announced on the plan's
thread before its launch. We read its changes: one line of the audit solver's time step (the
constraint multiplier is divided by the squared norm of the field), the step cap of the
minimizer raised from 600 to 1500, the static unbound control moved to a box of $`6.0`$, a
pion mass of $`1.0`$, seeds of its own and other minimizer settings, and for Row 1 finer
static grids, a smaller time step for the kicked runs and the gradient check evaluated on a
perturbed field. The
commit before it, `c986f27a`, on which the 3D runs of the first pass were made, changes memory
handling and adds a cache of relaxed fields; we found no equation changed in it.

For Rows 16 and 17 these runs are evidence, and the registered verdict stays with the first
pass: nothing in them refines a ladder.

| Group | Second-run record, every clause recomputed | What changed against the first pass |
| --- | --- | --- |
| Row 16 | 115, 26 and 49 clauses, none missed | Of the primary runs only `seed_sep11` on the fine grid and the control were made again. The seed reaches a gradient of $`4.6\times 10^{-5}`$ with its energy lower by $`7\times 10^{-8}\,f_\pi`$; binding and quadrupole move by less than $`2\times 10^{-5}`$ of their value. The control is unbound on both solvers, $`2E_1 - E_2 = -1.565`$ and $`-1.528`$. The audit run's tangency defect is $`2.5\times 10^{-7}`$ |
| Row 17 | 80, 25 and 49 clauses, none missed | Only the audit runs were made again: tangency defect $`2.8\times 10^{-7}`$, late radius equal to eight digits |
| Row 1 | Priority 1: 2 of 157 integrity clauses missed, no audit or physical clause | The gradient check reads $`3.0\times 10^{-8}`$, limit $`10^{-8}`$. On the coarse grid ($`100^3`$) the forward and backward ladders differ by $`2.83\,\%`$ of $`E_1`$ at separation $`1.2`$, limit $`2\,\%`$; on the fine grid by $`0.08\,\%`$ |

The control of Row 16 stores two energies and nothing else, as the note says: that the two
states are solitons of charge 1 and 2 is read from their energies ($`26.7`$ and $`55.0`$), not
from a stored degree.

## 3. Rows 13 and 14: the baryon

The record holds the radial profiles $`(F, \omega_0, \psi)`$ and their derivatives on 5000
nodes, in two boxes and from two solvers. We integrated every observable again with two rules,
the trapezoid in $`r`$ and Simpson's rule in $`\ln r`$, and put the profiles into the
Euler-Lagrange equations that we derived from the action of section 1 of the plan. The
residuals are $`5\times 10^{-6}`$ to $`7\times 10^{-6}`$ of the largest term, at the level of
the difference formula. With one constant off by $`5\,\%`$ the residual of the profile equation
rises to $`3.0\times 10^{-2}`$ ($`g_\omega`$), $`1.7\times 10^{-2}`$ ($`\kappa_4`$) and
$`5.7\times 10^{-3}`$ ($`m_\pi`$): the profiles are solutions of the plan's action at the
pinned constants.

| Quantity | Ours (Simpson, $`r_{\max} = 9`$) | Measured | Gate band |
| --- | --- | --- | --- |
| $`\mu_p/\mu_n`$ | $`-1.44309`$ | $`-1.4599`$ | within $`2.5\,\%`$ ($`1.15\,\%`$) |
| $`g_A`$ | $`0.82092`$ | $`1.275`$ | $`0.75`$ to $`1.35`$ |
| $`\Delta - N`$ | $`392.30\ \mathrm{MeV}`$ | $`293\ \mathrm{MeV}`$ | $`250`$ to $`450`$ |
| Proton charge radius | $`0.69606\ \mathrm{fm}`$ | $`0.841\ \mathrm{fm}`$ | $`0.50`$ to $`1.00`$ |
| Neutron radius squared | $`-0.24761\ \mathrm{fm}^2`$ | $`-0.116\ \mathrm{fm}^2`$ | below $`-0.05`$ |
| Neutron core and shell charge | $`+0.1473`$ and $`-0.1473`$, one sign change at $`0.536\ \mathrm{fm}`$ | positive core, negative shell | above $`0.05`$, below $`-0.05`$ |
| $`E_{\mathrm{EM}}^p - E_{\mathrm{EM}}^n`$ | $`+1.1526\ \mathrm{MeV}`$ | | above $`0.3`$ |
| Classical mass | $`1345.3\ \mathrm{MeV}`$ | $`938.9\ \mathrm{MeV}`$ | not gated |

The two rules agree to $`1.1\times 10^{-6}`$ and the two boxes to $`10^{-6}`$, the integral of
$`g_A`$ over the ball $`r \le 1.80`$ apart, which differs by $`3.7\times 10^{-4}`$ between the
boxes. The audit solver's 17 observables agree with the primary's to $`1.2\times 10^{-8}`$,
from profiles that differ by $`2\times 10^{-9}`$: two records, not one. The 3D relaxation
stands $`0.24\,\%`$ to $`4.64\,\%`$ from the radial values on the fine grid, limit $`5\,\%`$;
the largest is the neutron radius squared, down from $`5.25\,\%`$ on the coarse grid. For the
ball integral we read $`2.74\,\%`$ and $`3.81\,\%`$ where the note prints $`2.772\,\%`$ and
$`3.847\,\%`$: the note divides by the value of the smaller box and we by that of the larger.

Five things a reader of the verdict should know.

1. **The values were known.** The plan lists the author's earlier radial solve among its
   "disclosed exploratory pilots only, NOT blind returns", and the canonical page listed these
   numbers before the plan was filed. The gate bands were written after them. The registered
   pass shows that the numbers follow from the pinned action, on two solvers and on a 3D grid.
   It is not a test of a prediction made blind.
2. **Only the moment ratio is held close to a measurement.** The bands admit an axial coupling
   $`36\,\%`$ low, a splitting $`34\,\%`$ high, and a neutron radius squared of twice the
   measured size.
3. **The electrostatic clause points away from the row.** It is scored as a physical pass and it
   is the expected sign for that term, but it makes the proton heavier by $`1.15\ \mathrm{MeV}`$.
   The plan says that $`m_n \gt m_p`$ "is NOT tested": proton and neutron are degenerate in this
   action.
4. **Four clauses add less than their names say.** The isovector density is divided by its own
   integral, so $`Q_p - 1 = Q_n = (B - 1)/2`$ for any profile, and the two charge clauses cannot
   miss unless the clause on $`B`$ does. The target of the probe with $`f = 1`$ is 1 for the same
   reason, so that probe tests the response alone. The clause $`\Lambda_{\mathrm{tor}} = 0`$ of
   `mut_no_omega` cannot miss, since it reads vector fields stored as zeros; the drop of
   $`g_A`$ by $`60\,\%`$ is the part of that ablation that tests something.
5. **The probes are stored numbers.** The five external-field responses come from the producer's
   own record, added to the archive after the first results, and the perturbed solves behind
   them are not archived, as the note says. We recomputed their targets. The responses and the
   targets share one trapezoid rule: against our Simpson value the magnetic response stands at
   $`5.0\times 10^{-7}`$, inside the limit of $`10^{-6}`$, where the stored error is
   $`2.1\times 10^{-8}`$.

The three ablations are of formulas and of one field: they show which terms carry the numbers,
not that the code can fail. Without the $`\omega`$ field the neutron keeps its positive core
and negative shell, so the sign of the profile does not rest on that field; the size does.

## 4. Rows 16, 17 and 1: the numbers

No 3D field is archived. For these groups the energies, gradient norms, degrees and matrices
are stored summaries, which we read; the gaps, the reductions of the inertia and quadrupole
tensors, the events, the windows and the ledgers are computed by our script from them and from
the snapshot series.

**Row 16**, fine grid, second-run record:

| Quantity | Ours | Measured |
| --- | --- | --- |
| Classical binding $`2E_1 - E_2`$ | $`116.52\ \mathrm{MeV}`$ ($`114.47`$ and $`114.43`$ on the other grids, audit $`116.81`$) | $`2.22\ \mathrm{MeV}`$ |
| Rotor binding, the plan's form | $`236.53\ \mathrm{MeV}`$ | $`2.22\ \mathrm{MeV}`$ |
| Quadrupole moment $`Q_d`$ | $`+0.04551\ \mathrm{fm}^2`$ (audit $`+0.04558`$) | $`+0.286\ \mathrm{fm}^2`$ |
| Axial locking $`\Theta_\parallel/\bar\Theta_\perp`$ | $`5\times 10^{-4}`$ | |
| Free evolution, $`T = 12`$ | degree 2 kept, $`Q_d(t)`$ positive throughout, smallest core fraction $`0.9993`$ | |

The two seeds agree to $`2\times 10^{-5}`$ or better on every rung, the grids to $`1.8\,\%`$,
the boxes to $`0.2\,\%`$. Without both stabilizers the state collapses by $`t = 0.35`$; without
the $`\omega`$ field it contracts past $`0.78\,r_2`$ by $`t = 0.30`$. The halving runs hold
five samples each, at a cadence of $`0.5`$. These values too were stated in the plan
beforehand, from an earlier single-grid run: about $`115\ \mathrm{MeV}`$ and
$`+0.046\ \mathrm{fm}^2`$.

**Row 17**, fine grid:

| Quantity | Ours | Measured |
| --- | --- | --- |
| Energy per baryon, $`B = 1`$ to $`4`$ | $`14.551,\ 13.921,\ 13.500,\ 13.181`$ | |
| Break-up gap of $`B = 3`$ | $`174.95\ \mathrm{MeV}`$ (audit $`175.36`$) | |
| Break-up gap of $`B = 4`$ | $`215.06\ \mathrm{MeV}`$ (audit $`215.41`$) | $`19.8\ \mathrm{MeV}`$ to $`{}^3\mathrm{H} + p`$ |
| Total binding, $`B = 3`$ | $`291.5\ \mathrm{MeV}`$ | $`7.7`$ and $`8.5\ \mathrm{MeV}`$ |
| Total binding, $`B = 4`$ | $`506.5\ \mathrm{MeV}`$ | $`28.3\ \mathrm{MeV}`$ |
| Free evolution of $`B = 4`$, $`T = 8`$ | degree 4 kept, late radius equal between the grids to $`0.32\,\%`$ | |

The symmetric and the perturbed seeds agree to $`3\times 10^{-6}`$. No level and no halo
nucleus is computed, as the plan says.

**Row 1**, second-run record:

| Quantity | Fine grid ($`128^3`$) | Coarse grid ($`100^3`$) |
| --- | --- | --- |
| Energy above $`E_1`$ at separation $`1.2`$, lower of the two ladders, $`z`$ and diagonal | $`98.2\,\%`$ and $`103.9\,\%`$ of $`E_1`$ | $`97.8\,\%`$ and $`96.4\,\%`$ |
| Along the ladder | rises at every step to the last one run | same |
| Released at separation $`1.0`$ | one $`B = 1`$ soliton, energy equal to $`E_1`$ to $`10^{-9}`$ | same |
| Control | $`B = 2`$ separates into two lobes of degree 1 with vacuum between | same |
| Kicked runs | degree 1 kept, late core fraction at least $`0.9958`$, the strong kick sheds $`99\,\%`$ of its energy | |

Our script takes the barrier on the lower of the forward and backward energies at each
separation, as the author's verifier does; the page says "max" and names no branch. The note
prints the forward branch, $`98.27\,\%`$ and $`104.40\,\%`$ on the fine grid. The stored share
of the half-charge inside each lobe's ball rises along the ladder, $`0.68`$, $`0.96`$,
$`1.15`$ and $`1.26`$ on the fine grid along $`z`$: beyond the second step more than the
half-charge sits in the ball, so the density around the lobes is negative there.

In the first pass the same path on $`80^3`$ lost its charge from separation $`0.8`$ along
$`z`$ and $`1.0`$ along the diagonal, while the audit solver,
sixth order on the same grid, kept it and read $`+86.5\,\%`$ at separation $`1.0`$. The charge
is the baryon number of the soliton. The plan's words: "wall-electron charge quantization is a
separate sector", and the run shows an obstruction "along candidate paths", "not a global
algebraic theorem on all paths".

## 5. The author's record, checked

| Point | What we found |
| --- | --- |
| The archive | Three files at `vantasnerdan/emergence@d9bbb313`, each equal to its git hash and to the SHA-256 and size of the receipt. The commit is on a side branch and carries no tag |
| The pins | `f2913704` was made after the plan merged and recorded on the thread before the first run; `c986f27a` and `e5007432` follow it in one line. The verifier, the two summaries and the receipt of this pull request are equal, byte for byte, to those at `d9bbb313` |
| The four items we asked for on the thread | All in the note: the commit of each run, the triggers of the first pass with its raw record, the before and after of the re-solved seed and of the audit runs, and both records of the unbound control |
| The note's numbers | Every value of its tables that our script computes agrees to the digits printed, the two percentages of the ball integral of section 3 apart |
| The verifier | It was 2,263 lines at the pin and is 3,671 lines here, changed in three commits after the runs; the note lists the changes. It was read in full by an independent AI agent and not run. Where the page names a limit, the verifier uses it; where the page names none it sets its own, among them $`10^{-5}`$ on the toroidal equality of section 1 and $`10^{-4}`$ on the charges of the ablated profile. The verdicts it computes are ours. The "registered" verdicts it writes into both summaries are a constant of the script, and it does not compare them with the computed ones |
| Its fixtures | 82 by its own count. None expects Priority 4 for Rows 13 and 14, so the eight physical predicates of that group are not shown to fail; none raises a gradient above $`10^{-4}`$ or a pre-projection defect above $`10^{-5}`$, two of the limits behind the registered verdicts of Rows 16 and 17. Other points of that read are not carried here, since we checked only these against the file |
| The audit's fidelity flag | `equation_to_code_fidelity` is a literal `True` in the audit solver, as the note says, with a table of code lines in its place. The audit solver did carry a defect in its time step, found by its own tangency bound |
| Disclosed by the note, and left as printed | The kick of the two-baryon and four-baryon arms is a linearized shear at half strength; the core fraction was integrated with radii that differ from the frozen ones in the fourth digit; the ledger and Gauss extrema are taken at the snapshot cadence, the others per step; the matched ablation of section 2.4 was not run |

## 6. The decisions on the rows

Each row is decided on its own test, from the bar of [`MODELS.md`](../../../../../MODELS.md):
a cell reports what the model's own process returns; partial is a property that "comes out
with something still supplied ... or with part of the row open". The registered verdict of
each group is stated in its cells, for Rows 13 and 14 in the cell of Row 13, and it does not
decide the row by itself, as at M13.3 and M13.4.1. The reasons below were set beside every
cell that carries a mark on the row, and a reason that would also move one of those cells was
dropped.

### 6.1 Row 13, baryons: bound state. Partial

**Why.** A selected, stationary one-baryon state with nucleon properties comes out of the
column's pinned action, with no baryon quantity fitted, and its persistence in free evolution
is the result of Row 4. The row's test is "a stable three-quark composite", and the plan says
the state is "not an explicit three-valence-quark bound state": $`N_c = 3`$ is supplied.
M5 holds partial on this row for a stationary, perturbation-stable state with "three-quark
statistics and quantization open", and M4 for a state that breaks under perturbation; the same
reading gives partial here.

**What can move it.** A bound state in which three units of quark number are returned by the
column's own process, stable against break-up.

| # | Idea, the author's to take or leave | It can pass | It can miss |
| --- | --- | --- | --- |
| 1 | The nucleon in motion: free 3D evolution of the soliton rotating in isospace at the rate of the nucleon, the convention for that rate fixed before the run | Charge, radius and rotation hold over the run | It radiates pions and spins down |
| 2 | Quark levels in the soliton's background, with the coupling fixed by meson data before the run | A discrete level that holds three quarks, total energy below three free quarks | No bound level, or no minimum at a finite radius |

For idea 1 the convention matters: from $`\Lambda = 0.3533`$ the rate is $`1.42\,f_\pi`$ if read
as $`J/\Lambda`$ and $`2.45\,f_\pi`$ if read as $`\sqrt{J(J+1)}/\Lambda`$, on either side of
$`m_\pi = 1.51\,f_\pi`$. The idea settles the clause "stable" for the nucleon itself and not
the three quarks. Idea 2 is outside the pinned action, so it is a change of the candidate.
**Down:** an error in the currents or in the action behind them, or idea 1 failing at the
convention fixed beforehand.

### 6.2 Row 14, baryons: mass ordering and charge profile. Partial

**Why.** One clause of two is returned. The neutron's positive core and negative shell come
out in two boxes, on two solvers and, through the radius, on two 3D grids. The mass ordering
does not: the action has no isospin breaking, and the one splitting computed makes the proton
heavier. M5 holds partial on this row with the other half, the direction of the ordering
measured and the profile not resolved.

**What can move it.** The neutron heavier than the proton from a source of isospin breaking
fixed without the neutron-proton difference, with the profile kept.

| # | Idea, the author's to take or leave | It can pass | It can miss |
| --- | --- | --- | --- |
| 1 | A strong splitting from a term whose strength a meson quantity fixes | A strong part above $`+1.15\ \mathrm{MeV}`$, so that with the electrostatic term the neutron is heavier | A smaller part, or one of the other sign |

The idea is outside the pinned action. Not offered: a strong shift fitted to the measured
difference, which the bar counts as a calibration; and the neutron radius with the next meson
level kept, which would narrow a caveat and not serve the sentence above. **Down:** the signs
of core and shell lost once the truncation is relaxed. If idea 1 returns the wrong order in a
resolved run, the mass clause becomes a documented negative beside a profile that stands.

### 6.3 Row 16, deuteron. Partial

**Why.** Both observables of the row come out of the column's own process: a two-baryon state
below two one-baryon states, on three grids, from two seeds and on the audit solver, with a
quadrupole moment of the measured sign, and it persists in free evolution. Part of the row is
open: the binding is 52 times the measured one, over 100 times in the rotor form, the
quadrupole is a sixth of the measured value, and no zero-point energy is computed, so the sign
of the binding of the quantum state is not shown.

No column has a mark on this row, so this decision sets how it is read. M5 stays at 🚧 on it,
"tested below the resolution bar; no validation claim", with a binding that is not citable
between its grids and a quadrupole of the wrong sign; that is not the case here. The same cell
quotes a quadrupole of $`0.24`$ and $`0.15`$ from a functional that is not that column's own
field, and M10 quotes values that are calibrations. The reason for the mark is therefore that
the observables are computed on the column's own pinned process and converged there. It is not
the size of the numbers.

**The registered verdict** is inconclusive on numerics, and the cell says so. Its four missed
clauses have three causes: one seed of two short of its gradient limit, a control that
returned vacuum on both solvers, and a defect of the audit solver. Every physical clause held
on the first pass.

**What can move it.** A two-baryon state bound after the leading quantum corrections by an
amount of the measured order, with a quadrupole moment of the measured order, in a registered
run with every limit met.

| # | Idea, the author's to take or leave | It can pass | It can miss |
| --- | --- | --- | --- |
| 1 | The zero-point energy of the low vibrations of the $`B = 2`$ and $`B = 1`$ states, with one operator | The binding stays positive and falls toward the MeV scale | It turns zero or negative, or stays near $`100\ \mathrm{MeV}`$ |
| 2 | The relative motion of two solitons in the attractive channel quantized on energies of the column's own runs, the quadrupole averaged over that state | A bound level and a quadrupole well above $`0.0455`$, toward $`0.286\ \mathrm{fm}^2`$ | No bound level, or a quadrupole that stays at the classical value or turns negative |

Not offered: the same runs registered again with the corrected solver, whose outcome is known.
**Down:** zero or negative binding under idea 1, a negative quadrupole in the quantum state,
or a finer grid on which the two-baryon state is no longer the lower one.

### 6.4 Row 17, nuclear structure. Partial

**Why.** The row's regime is `both` and its test names three things. One is partly returned:
four points of a binding curve, the energy per baryon falling from $`B = 1`$ to $`4`$ on three
grids, each state below every break-up channel, with the four-baryon state kept in free
evolution. Levels and halo nuclei are not computed. The bar gives partial to a property that
comes out "with part of the row open".

This is the first mark on the row, and of the four it is the least firm. M5 stays at 🚧 on it
while quoting a classical $`{}^4\mathrm{He}`$ from a Skyrme-type soliton that is not that
column's own field; the reason for the mark here is again the column's own pinned process,
with a sequence over four baryon numbers and their break-up channels. The total binding is 34
to 38 times the measured one at $`B = 3`$ and 18 times at $`B = 4`$.

**The registered verdict** is an audit conflict, and the cell says so. The primary runs met
every clause; the one miss was the audit solver's defect. The corrected audit, run after the
first pass, meets every limit, and the registered verdict stays.

**What can move it.** The binding curve past $`B = 4`$ with at least one computed nuclear
level, compared with measurement.

| # | Idea, the author's to take or leave | It can pass | It can miss |
| --- | --- | --- | --- |
| 1 | Minima at $`B = 5`$ to $`8`$, from several seeds on two grids | The gain per baryon drops after $`B = 4`$, with the gaps of $`B = 5`$ and $`B = 8`$ against a four-baryon core near zero or negative, as in nature | The binding per baryon keeps rising smoothly |
| 2 | The first excited level of $`B = 4`$ from the column's own inertia tensor, the range that counts fixed before the run | A level within that range of the measured $`20\ \mathrm{MeV}`$ | A level outside the range |

Not offered: halo lifetimes. A classical state bound by hundreds of MeV has no weakly bound
neutron, so that route waits for the binding scale. **Down:** break-up gaps that turn zero or
negative with zero-point energies, or a lower minimum on finer grids that is separated
clusters.

### 6.5 Row 1, charge quantization. Stays not yet tested

**Why.** The row sits in the electron block and its test names $`e`$: "integer topological
charge; a split $`e \to e/2 + e/2`$ impossible". M13.8 reads the baryon number of the soliton.
The column's electron is on the wall, and its charge is a member of a chosen set: assigned, not
returned, which is where M8 and M12 stand on this row. The plan puts the two apart:
"wall-electron charge quantization is a separate sector".

Four other reasons were looked at and dropped, because each would also move M5's partial on
this row: that the integer holds by construction, that only two paths were tried, that the
energy still rises at the last step, and that the numerics missed limits. So the row does not
stay for its registered verdict, which is inconclusive on both passes, the second for two
small misses on the coarse grid. It stays for the charge that was read. M5, M7 and M6 hold
partial here for a charge read on the object that each column offers as its electron. M4's
documented negative is for a charge sign "imposed via `cos(source_offset)`, not emergent from
wave physics"; nothing here reads the electron's charge, so the row is not a negative either.

The cell now reports what was run.

**What can move it.** A unit of electric charge read on a state that the column's process
returns and that the column offers as its carrier, coming out in whole units while an attempt
to divide it fails on converged grids.

| # | Idea, the author's to take or leave | It can pass | It can miss |
| --- | --- | --- | --- |
| 1 | The electron as a returned state, its charge read from the flux of the run | One unit for every state the process settles, where other values were open to it | The flux follows the value put in, or settled states carry other values |

The idea needs a change of the candidate. **Looked at and not offered:** the ladder past
separation $`1.2`$, which would improve what was run but leaves the charge that is read
unchanged, and whose lobes already hold more than a half-charge each; the anomaly conditions
as the source of the unit, since two homogeneous conditions on five charges admit non-integer
sets and a vectorlike electron cancels for any charge; and a search for a lobe of fractional
charge with vacuum around it, which a continuous field cannot hold, so the search cannot miss
but by numerics. **Down:** from here the one step is a documented negative, a resolved state
of the column's process that carries a fraction of the unit and persists.

## 7. Not checked

The solver, the audit solver and the radial producer were read where their commits changed
them and for the definitions of the observables; they were not run, and the lines the commits
did not touch were not audited. The 3D fields behind every stored summary: energies, gradient
norms, degrees, inertia and quadrupole matrices, core fractions and per-step extrema are read
as stored, and so are the half-charges, lobe shares, cut values and cap statuses of Row 1.
Whether the constrained states of Row 1 are minima. The perturbed solves behind the five
probe responses. The degree and the gradient of the unbound control. The normalization of
$`g_A`$ and the collective-coordinate formulas for the moments, taken from the plan as stated.
The fixtures of the verifier beyond the statements of section 5. Whether the kick of the
two-baryon and four-baryon arms at half strength changes their outcome. The figure, which was
not regenerated or compared with the data. The commit of each run, which the records do not
carry: it is taken from the note and the thread. The measured values are the standard ones, set
beside the model's for scale, and not a fit.

*This review was prepared with AI assistance: an AI agent recomputed the records with its own
script and drafted this text, an independent AI agent read the author's verifier, a third gave
an independent judgment on the five rows from a neutral brief, and two more audited the
numbers and the reasoning of a draft.*
