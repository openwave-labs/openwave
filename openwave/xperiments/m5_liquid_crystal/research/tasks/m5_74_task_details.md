# M5.74: the kicked relaxation at 3/2, where the ½ line goes along its negative direction

> Opened 2026-12-14 (UTC) on the author's answer to the results of [M5.73](m5_73_task_details.md) ([discussioncomment-20379836](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20379836)): "Agreed: the positive-norm pair-to-director vector at coupling 0.051, δ = 0.03, ε = δ/10 (value −5.680709). Please also run the opposite sign of the kick, and report the endpoint's spectator split, which axis it picks, and the energy drop." Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md). It follows [M5.70](m5_70_task_details.md), whose supplementary read found the negative values ([findings](m5_70_hessian_findings.md)), and M5.73, whose checks they survived ([findings](m5_73_findings.md)).

**Status: a stub.** No plan was written when this document was opened; nothing runs before a plan, its audit and the user's go. A run on a grid in two dimensions at least, sized against one go before it is planned.

## The task

Start from the stored ½ line of M5.70 at the key the author names (coupling 0.051, δ = 0.03, ε = δ/10), displace it along the stored vector of positive kinetic norm at the half-integer number 3/2 (value −5.680709, a pair-to-director vector), with both signs of the displacement, and relax the energy. Report where each relaxation ends: the energy drop, the split of the two spectator axes at the endpoint, and which axis the endpoint picks.

## The author's expectation, stated before any plan

"So I would pre-register an expectation for your kick: the 3/2 kick lowers the energy, and the endpoint splits the spectator pair, with the two signs of the kick (or the two spectator choices) reaching mirror-equivalent endpoints of equal energy. If your endpoint differs, that is the more interesting outcome."

The author adds that a calculation on the author's side (in a release candidate of the review, not read on OpenWave) found that "the core escapes into a split of the two spectator axes, and the pair-spectator amplitude then decays back to ~10⁻⁶. The two spectator axes are equivalent, and the action selects neither." These sentences are recorded as the author's statements, evidence and not resolution; the plan fixes its own words before any run and does not tune a method toward them.

## The author's reading of the trend at zero coupling, with two tests

The expression that described the zero-coupling values of M5.73 was rewritten by the author as

```math
-\frac{(2\nu - 1)^2}{8 \nu^2} = -\frac{1}{2} \left( \frac{\ell}{\nu} \right)^2 , \qquad \ell = \nu - \frac{1}{2}
```

with the reading: "It does not depend on the radius. So it looks like pure angular algebra of the quartic on that background, with no radial balance: the quartic-only action has no quadratic gradient term to supply one. This is a hint, not a derivation. A separable ansatz at zero coupling should show whether it is exact in the continuum." A second test named by the author: whether a quadratic term acting only on the minor block removes the zero-coupling trend. Both are candidates for this task's plan, or for a short task of their own; the plan decides and says why.

## A read the author names as separate

"Your rows have no quadratic term, so the kinetic operator of record comes from the time-space commutators and depends on the gradients. Its sign on the lowest two vectors, on one stored background, would settle the dynamics. It is not needed for the kick, since the positive-norm vector is already negative." The plan states whether this read is taken here or left out, with the reason.

## What a plan has to settle

1. **The grid and the functional.** The read of M5.70 works on a radial reduction at a fixed angular number; a displacement at the number 3/2 on a ½ line leaves that reduction. The plan fixes the grid (the disk in two dimensions at least, or the full lattice), the functional as the registry of record gives it ([`m5_theory_canonical.md`](../m5_theory_canonical.md)), the boundary, and how the stored line and the stored vector are carried onto it, with a check that the carried state reproduces the stored energy and the stored value.
2. **The kick.** Its amplitude ladder, both signs, and the test that the energy falls at second order as the stored value predicts before any relaxation starts.
3. **The relaxation.** The method, the stopping rule, the residual gate, and what "an endpoint" means when the descent leaves the disk or reaches the wall.
4. **Words fixed before the run.** For the energy drop, for the endpoint's spectator split, for the equality of the two signs' endpoints; each with its bar and with what it does not license. The author's expectation is one outcome among the plan's, and the plan says which outcomes would differ from it.
5. **Controls that can fail.** A relaxation from a state with no negative direction that must return to its start; a constructed two-well problem on which the two signs must reach mirror endpoints; the failing input of each.
6. **The run budget.** One go is capped at 48 hours of wall time on one workstation; the size in a machine-free unit, set against that cap, with the cut order.
7. **The two tests of the zero-coupling trend and the read of the kinetic operator of record**: in or out, with the reason.
